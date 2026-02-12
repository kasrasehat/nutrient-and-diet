import json
import os
import zlib
from typing import Any, Dict, List, Optional, Tuple, Literal

import tiktoken
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from app.models.schemas import IngredientExtractionOutput, IngredientNutrientRequest, ServeSize
from app.agents.ingredient_config import (
    INGREDIENT_SYSTEM_PROMPT,
    INGREDIENT_SYSTEM_PROMPT_VERSION,
    INGREDIENT_PROMPT_CACHE_RETENTION,
    INGREDIENT_PROMPT_CACHE_SHARDS,
    INGREDIENT_REDIS_TTL_SECONDS,
)
from RAG.rag_system import get_vectordb_state
from logging_config import get_logger


logger = get_logger(__name__)

# Approximate USD prices per 1M tokens (update to match your account)
_INGREDIENT_MODEL_PRICING = {
    "gpt-4o-mini": {"input_per_million": 0.15, "output_per_million": 0.60},
    "gpt-4.1": {"input_per_million": 5.0, "output_per_million": 15.0},
    "gpt-4o": {"input_per_million": 5.0, "output_per_million": 15.0},
    "gpt-5": {"input_per_million": 5.0, "output_per_million": 15.0},
    "gpt-5.1": {"input_per_million": 5.0, "output_per_million": 15.0},
}


def _estimate_tokens(text: str, model_name: str) -> int:
    """Estimate token count for a given text and model."""
    base_model = model_name
    # tiktoken might not know about future models; map them to a close family
    if model_name in {"gpt-5", "gpt-5-1"}:
        base_model = "gpt-4o-mini"
    try:
        enc = tiktoken.encoding_for_model(base_model)
        return len(enc.encode(text))
    except Exception:
        # Fallback: rough heuristic 4 chars per token
        return max(1, len(text) // 4)


def _cost_for_ingredient_model(model_name: str, input_tokens: int, output_tokens: int) -> float:
    """Compute approximate USD cost for ingredient extraction model."""
    pricing = _INGREDIENT_MODEL_PRICING.get(model_name)
    if not pricing:
        return 0.0
    in_price = pricing["input_per_million"]
    out_price = pricing["output_per_million"]
    input_cost = input_tokens / 1_000_000 * in_price
    output_cost = output_tokens / 1_000_000 * out_price
    return input_cost + output_cost


def _cost_for_ingredient_model_with_cached_input(
    model_name: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int,
) -> float:
    """
    Compute USD cost using actual usage, including cached prompt tokens.

    Note: Cached prompt tokens are typically billed at a discounted multiplier.
    We keep this configurable because pricing/discounts can vary by model/account.
    """
    pricing = _INGREDIENT_MODEL_PRICING.get(model_name)
    if not pricing:
        return 0.0

    in_price = float(pricing["input_per_million"])
    out_price = float(pricing["output_per_million"])

    cached_multiplier = float(os.getenv("OPENAI_CACHED_INPUT_MULTIPLIER", "0.1") or 0.1)
    if cached_multiplier < 0:
        cached_multiplier = 0.0

    cached_tokens = max(0, int(cached_tokens or 0))
    prompt_tokens = max(0, int(prompt_tokens or 0))
    completion_tokens = max(0, int(completion_tokens or 0))

    non_cached_prompt_tokens = max(0, prompt_tokens - cached_tokens)

    input_cost = (non_cached_prompt_tokens / 1_000_000) * in_price
    cached_input_cost = (cached_tokens / 1_000_000) * in_price * cached_multiplier
    output_cost = (completion_tokens / 1_000_000) * out_price
    return float(input_cost + cached_input_cost + output_cost)


def _extract_usage_tokens(raw_msg: Any) -> Tuple[int, int, int]:
    """
    Best-effort extraction of (prompt_tokens, completion_tokens, cached_tokens)
    from LangChain's AIMessage.response_metadata across providers/endpoints.
    """
    if raw_msg is None:
        return 0, 0, 0
    try:
        meta = raw_msg.usage_metadata
        input_tokens = meta["input_tokens"]
        output_tokens = meta["output_tokens"]
        cached_tokens = meta["input_token_details"]["cache_read"]
        return input_tokens, output_tokens, cached_tokens
    except Exception:
        return 0, 0, 0


def _stable_json_dumps(obj: dict) -> str:
    """Stable serialization to avoid accidental cache misses."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _crc32_u32(text: str) -> int:
    return zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF


def _build_prompt_cache_key(prefix_version: str, model: str, shard: int) -> str:
    # Keep this stable. Change prefix_version when INGREDIENT_SYSTEM_PROMPT changes.
    return f"ingredient_extract:{prefix_version}:model={model}:shard={shard}"


def find_weight_per_serve(
    food_name: str,
    model_name: str = "gpt5-low",
) -> Tuple[float, str, float]:
    """
    Use an LLM to estimate a typical per‑serve weight/volume for a food.

    The function returns a single float which represents:
      - milliliters (ml) for beverages and liquids, or
      - grams (g) for solids and semi‑solids.

    The caller is responsible for interpreting the unit based on the food
    (e.g., drinks → ml, snacks/solids → g). If the LLM call fails for any
    reason, this function falls back to 100.0 (100 g / 100 ml).
    """
    name = (food_name or "").strip()
    if not name:
        return 100.0, "g", 0.0

    # Use Redis-based cache keyed only by dish/food name
    try:
        state = get_vectordb_state()
        redis_serving_size = state["redis_serving_size"]
    except Exception as e:
        logger.warning(f"[SERVE_LLM] Failed to get redis_serving_size client: {e}")
        redis_serving_size = None

    cache_key = name
    if redis_serving_size is not None:
        try:
            cached = redis_serving_size.hgetall(cache_key)
        except Exception as e:
            logger.warning(f"[SERVE_LLM] Redis hgetall failed for serving size: {e}")
            cached = {}

        if cached:
            try:
                w_str = cached.get("w")
                unit = cached.get("unit") or "g"
                cost_str = cached.get("cost_usd", "0.0")
                if w_str is not None:
                    w = float(w_str)
                    cost = float(cost_str or 0.0)
                    logger.info(
                        "[SERVE_LLM] Cache hit for %r -> %s %s (cost_usd=%s)",
                        name,
                        w,
                        unit,
                        cost,
                    )
                    return w, unit, cost
            except Exception as e:
                logger.warning(f"[SERVE_LLM] Failed to parse cached serving size for {name!r}: {e}")

    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        logger.warning("[SERVE_LLM] OPENAI_API_KEY not set; falling back to 100.0")
        return 100.0, "g", 0.0

    # Use the same alias mapping convention as the ingredient extractor
    alias_map = {
        "gpt40": "gpt-4o",
        "gpt-40": "gpt-4o",
        "gpt4o": "gpt-4o",
        "gpt4o-mini": "gpt-4o-mini",
        "gpt-4o-mini": "gpt-4o-mini",
        "gpt5-low": "gpt-5",
        "gpt5-medium": "gpt-5",
        "gpt5-high": "gpt-5",
        "gpt5-nano": "gpt-5-nano",
        "gpt-5-nano": "gpt-5-nano",
        "gpt5-1": "gpt-5-1",
    }
    chosen_model = alias_map.get(model_name, model_name)

    _llm_kwargs = {
        "model": chosen_model,
        "temperature": 0,
        "top_p": 1,
        "api_key": openai_api_key,
    }
    if chosen_model in ["gpt-5", "gpt-5-1"]:
        _llm_kwargs["reasoning"] = {"effort": "low"}

    model = ChatOpenAI(**_llm_kwargs)

    system_instructions = """
    You are an expert nutrition scientist and food technologist.
    Your task is to estimate a typical *per serving* amount for a single named food or beverage.

    Rules:
    - Decide whether to report the serving in grams ("g") or milliliters ("ml"):
    - Use "ml" for beverages and other liquids (soft drinks, juices, milk, smoothies, etc.).
    - Use "g" for solids and semi-solids (snacks, chocolate bars, chips, nuts, bread, etc.).

    Output format:
    - Return ONLY a single JSON object with exactly two keys: "value" and "unit".
    - "value" must be a positive number.
    - "unit" must be exactly "g" or "ml".
    - Do NOT include any additional keys, explanations, text, or formatting.
    """

    prompt = (
        system_instructions
        + "\n\n"
        + f'Food name: "{name}"\n\n'
        + 'Return JSON: {"value": <number>, "unit": "g" or "ml"}'
    )

    # Guardrail: enforce JSON schema via structured output
    structured_model = model.with_structured_output(ServeSize)

    try:
        # Estimate input tokens & cost
        input_tokens = _estimate_tokens(prompt, chosen_model)

        result: ServeSize = structured_model.invoke(prompt)
        value = float(result.value)
        unit = str(result.unit).strip().lower()

        if unit not in {"g", "ml"} or value <= 0:
            raise ValueError(f"Invalid serve size response: value={value!r}, unit={unit!r}")

        # Estimate output tokens & compute cost similar to extract_ingredients_direct
        try:
            result_json = result.model_dump_json()
        except Exception:
            result_json = ""
        output_tokens = _estimate_tokens(result_json, chosen_model)
        cost_usd = _cost_for_ingredient_model(chosen_model, input_tokens, output_tokens)
        cost_message = (
            f"[COST] ServeSize model={chosen_model} "
            f"input_tokens={input_tokens} output_tokens={output_tokens} "
            f"cost_usd={cost_usd:.6f}"
        )
        logger.info(cost_message)

        logger.info(f"[SERVE_LLM] {food_name!r} -> {value} {unit}")

        # Cache result for future calls
        if redis_serving_size is not None:
            try:
                redis_serving_size.hmset(
                    cache_key,
                    {
                        "w": str(value),
                        "unit": unit,
                        "cost_usd": str(cost_usd),
                    },
                )
            except Exception as e:
                logger.warning(f"[SERVE_LLM] Redis hmset failed for serving size cache: {e}")

        return value, unit, cost_usd
    except Exception as e:
        logger.warning(
            f"[SERVE_LLM] Failed to infer serving size for {food_name!r}: {e}; "
            "falling back to 100.0"
        )
        return 100.0, "g", 0.0


def extract_ingredients_direct(
    request: IngredientNutrientRequest,
    model_name: str = "gpt5-low",
) -> Tuple[IngredientExtractionOutput, float]:
    
    """
    Checks if the query exists in cached data in redis.
    If it does, it returns the cached data.
    If it does not, it extracts the ingredients from the query using a structured output LLM model.
    It then caches the data in redis.
    It then returns the extracted ingredients and the cost of the model.
    """
    state = get_vectordb_state()
    redis_client_ingredient = state["redis_client_ingredient"]
    # Exclude weight so that the same dish/description/cuisine_type/source
    # share a cache entry regardless of requested portion size.
    request_payload = request.model_dump(exclude={"serving_size"})
    cache_key = _stable_json_dumps(request_payload)
    stored_state = redis_client_ingredient.hgetall(cache_key)
    if stored_state:
        result_raw = stored_state.get("result")
        cost_raw = stored_state.get("cost_usd")
        cost_usd = 0.0 
        if isinstance(result_raw, bytes):
            result_raw = result_raw.decode("utf-8")
        if isinstance(cost_raw, bytes):
            cost_raw = cost_raw.decode("utf-8")
        if result_raw and cost_raw:
            result = IngredientExtractionOutput.model_validate_json(result_raw)
            total_amount = sum([ing.amount for ing in result.ingredients])
            if request.serving_size.unit == "g" or request.serving_size.unit == "ml":
                inv_weight_factor = request.serving_size.value/total_amount
            elif request.serving_size.unit == "per_serve":
                w, unit, cost_usd = find_weight_per_serve(request.dish_name, model_name="gpt5-low")
                inv_weight_factor = (request.serving_size.value*w)/total_amount
            else:
                w, unit, cost_usd = find_weight_per_serve(request.dish_name, model_name="gpt5-low")
                inv_weight_factor = w / total_amount
            for ing in result.ingredients:
                ing.amount = round(ing.amount * inv_weight_factor, 2)
                if ing.sub_ingredients:
                    for sub_ing in ing.sub_ingredients:
                        sub_ing.amount = round(sub_ing.amount * inv_weight_factor, 2)
            
            cached_output = result
            cached_cost = float(cost_raw) + cost_usd
            logger.info(
                f"[CACHE] IngredientExtraction cache hit for dish={request.dish_name} "
                f"model={model_name}"
            )
            return cached_output, cached_cost

    # Cache miss: fall through to live extraction

    openai_api_key = os.getenv("OPENAI_API_KEY")

    # Dynamic router model instantiation logic
    alias_map = {
        "gpt40": "gpt-4o",
        "gpt-40": "gpt-4o",
        "gpt4o": "gpt-4o",
        "gpt4o-mini": "gpt-4o-mini",
        "gpt-4o-mini": "gpt-4o-mini",
        "gpt5-low": "gpt-5",
        "gpt5-medium": "gpt-5",
        "gpt5-high": "gpt-5",
        "gpt5-nano": "gpt-5-nano",
        "gpt-5-nano": "gpt-5-nano",
        "gpt5-1": "gpt-5-1",  # Added gpt5-1 as requested
    }
    chosen_model = alias_map.get(model_name, model_name)

    # Human-readable portion/serving description for the runtime JSON
    if request.serving_size is not None and request:
        portion_desc = f"{request.serving_size.value}{request.serving_size.unit} for one person"
    else:
        portion_desc = "per serve for one person"

    # Build runtime input as compact JSON in the *user* message (dynamic suffix)
    runtime_input: Dict[str, Any] = {
        "dish_name": request.dish_name,
        "description": request.description or None,
        "cuisine_type": request.cuisine_type or None,
        "serving_size": (
            {"value": request.serving_size.value, "unit": request.serving_size.unit}
            if request.serving_size is not None
            else None
        ),
        "requested_portion_size_text": portion_desc,
    }
    runtime_json = _stable_json_dumps(runtime_input)

    messages = [
        SystemMessage(content=INGREDIENT_SYSTEM_PROMPT),  # static prefix (cacheable)
        HumanMessage(content=runtime_json),               # dynamic suffix
    ]

    # Shard prompt_cache_key for higher volume (avoid ~15 req/min overflow per key).
    shard = 0
    if INGREDIENT_PROMPT_CACHE_SHARDS > 1:
        shard = _crc32_u32(cache_key) % INGREDIENT_PROMPT_CACHE_SHARDS

    prompt_cache_key = _build_prompt_cache_key(
        prefix_version=INGREDIENT_SYSTEM_PROMPT_VERSION,
        model=chosen_model,
        shard=shard,
    )

    _llm_kwargs: Dict[str, Any] = {
        "model": chosen_model,
        "temperature": 0,
        "top_p": 1,
        "api_key": openai_api_key,
        # Prompt caching is implemented on the Responses API.
        "use_responses_api": True,
        "prompt_cache_retention": INGREDIENT_PROMPT_CACHE_RETENTION,
        "request_timeout": 60,
        "max_retries": 2,
    }

    if chosen_model in ["gpt-5", "gpt-5-1"]:
        _llm_kwargs["reasoning"] = {"effort": "low"}

    model = ChatOpenAI(**_llm_kwargs)

    # Configure model with structured output + include raw for cached_tokens best-effort logging
    structured_llm = model.with_structured_output(IngredientExtractionOutput, include_raw=True)

    resp = structured_llm.invoke(
        messages,
        prompt_cache_key=prompt_cache_key,
        prompt_cache_retention=INGREDIENT_PROMPT_CACHE_RETENTION,
    )

    parsing_error = resp.get("parsing_error") if isinstance(resp, dict) else None
    if parsing_error:
        raise parsing_error

    result: IngredientExtractionOutput
    raw_msg = None
    if isinstance(resp, dict) and "parsed" in resp:
        result = resp["parsed"]
        raw_msg = resp.get("raw")
    else:
        # Fallback: older langchain versions may not return the dict wrapper.
        result = resp  # type: ignore[assignment]

    # Estimate output tokens based on the structured result JSON
    try:
        result_json = result.model_dump_json()
    except Exception:
        result_json = ""

    # Prefer actual token usage from the raw provider response (includes cached_tokens).
    prompt_tokens, completion_tokens, cached_tokens = _extract_usage_tokens(raw_msg)

    # Fall back to estimation if usage isn't available (some providers/endpoints don't return usage).
    output_tokens = completion_tokens or _estimate_tokens(result_json, chosen_model)

    # Approximate input token count from system + runtime JSON (schema/tool prefix may add additional tokens)
    input_tokens = prompt_tokens or _estimate_tokens(
        INGREDIENT_SYSTEM_PROMPT + "\n" + runtime_json, chosen_model
    )

    cost_usd = _cost_for_ingredient_model_with_cached_input(chosen_model, input_tokens, output_tokens, cached_tokens)
    logger.info(
        f"[COST] IngredientExtraction model={chosen_model} "
        f"input_tokens~={input_tokens} output_tokens~={output_tokens} "
        f"cached_tokens={cached_tokens} prompt_cache_key={prompt_cache_key} "
        f"cost_usd~={cost_usd:.6f}"
    )

    cached_results = {"result": result_json, "cost_usd": str(cost_usd)}
    redis_client_ingredient.hmset(cache_key, cached_results)
    # TTL is optional; best-effort
    try:
        redis_client_ingredient.expire(cache_key, INGREDIENT_REDIS_TTL_SECONDS)
    except Exception:
        pass

    return result, cost_usd


def extract_branded_food_ingredients(
    dish_name: str,
    ingredients_text: str,
    serving_size_value: float,
    serving_size_unit: str,
    model_name: str = "gpt5-low",
) -> Tuple[IngredientExtractionOutput, float]:
    """
    Extract ingredients from a branded food ingredient statement string.
    Rules:
      - Ingredients are listed by weight (descending).
      - Remove sub-ingredients (content in parentheses/brackets).
      - Estimate weight for each ingredient summing to serving_size_value.
    """
    openai_api_key = os.getenv("OPENAI_API_KEY")
    
    alias_map = {
        "gpt40": "gpt-4o",
        "gpt-40": "gpt-4o",
        "gpt4o": "gpt-4o",
        "gpt4o-mini": "gpt-4o-mini",
        "gpt-4o-mini": "gpt-4o-mini",
        "gpt5-low": "gpt-5",
        "gpt5-medium": "gpt-5",
        "gpt5-high": "gpt-5",
        "gpt5-nano": "gpt-5-nano",
        "gpt-5-nano": "gpt-5-nano",
        "gpt5-1": "gpt-5-1",
    }
    chosen_model = alias_map.get(model_name, model_name)

    _llm_kwargs = {
        "model": chosen_model,
        "temperature": 0,
        "top_p": 1,
        "api_key": openai_api_key,
        "model_kwargs": {"top_k": 1},
    }
    if chosen_model in ["gpt-5", "gpt-5-1"]:
        _llm_kwargs["reasoning"] = {"effort": "low"}

    model = ChatOpenAI(**_llm_kwargs)
    structured_llm = model.with_structured_output(IngredientExtractionOutput)

    system_prompt = """
    You are an expert food scientist. 
    You are given an ingredient statement from a food label.
    
    Your Task:
    1. Parse the ingredient list.
    2. Remove any sub-ingredients (text inside parentheses or brackets). Keep only the main ingredient name.
    3. You are given a Total Serving Size (Value + Unit).
    4. Estimate the amount/weight of each ingredient in a way that:
       - The sum of all ingredient amounts equals the Total Serving Size value (exactly).
       - The amounts follow the descending order (first ingredient has most weight).
       - The serving size unit should be one of the following: g, ml with respect to the ingredient.
       - Do not return zero for amount of any ingredient.
       for example, soda serving size unit is "ml" but if sugar is present in the ingredient list, the serving size unit for sugar should be "g".
    5. Return the list of given ingredients with non_zero amount and corresponding serving size unit.
    6. you are disallowed to change, remove, or add any ingredients. 
    7. You are disallowed to determine the amount of any ingredient to be zero.
    
    Output Format:
    - dish_name: Use the provided dish name.
    - ingredients: List of ingredients with 'name', 'amount', 'unit'.
      - 'unit' (should be "g" or "ml". If not provided, use "g").
      - 'sub_ingredients' should be None or empty.
    """

    user_content = f"""
    Dish Name: {dish_name}
    Ingredient Statement: "{ingredients_text}"
    Total Serving Size: {serving_size_value} {serving_size_unit}
    """

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_content),
    ]

    try:
        # Estimate input tokens
        input_tokens = _estimate_tokens(system_prompt + user_content, chosen_model)

        result: IngredientExtractionOutput = structured_llm.invoke(messages)
        
        # Estimate output tokens & cost
        try:
            result_json = result.model_dump_json()
        except Exception:
            result_json = ""
            
        output_tokens = _estimate_tokens(result_json, chosen_model)
        cost_usd = _cost_for_ingredient_model(chosen_model, input_tokens, output_tokens)

        logger.info(
            f"[COST] BrandedExtraction model={chosen_model} "
            f"input_tokens~={input_tokens} output_tokens~={output_tokens} "
            f"cost_usd~={cost_usd:.6f}"
        )
        
        return result, cost_usd

    except Exception as e:
        logger.error(f"Failed to extract branded ingredients: {e}")
        # Return empty/dummy result to avoid crashing
        # Ideally we should construct a dummy output
        return IngredientExtractionOutput(
            dish_name=dish_name, 
            ingredients=[]
        ), 0.0