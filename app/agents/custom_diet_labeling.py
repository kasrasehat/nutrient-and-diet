import json
import os
from typing import Any, Tuple, Dict

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from app.agents.labeling_agent import diet_labeling_agent
from app.agents.diet_config import DIET_LLM_MODEL
from app.agents.custom_ingred_find import _estimate_tokens, _cost_for_ingredient_model
from app.models.schemas import FoodLabelingInput, DietLabelingOutput
from RAG.rag_system import get_vectordb_state
from logging_config import get_logger


logger = get_logger(__name__)


DIET_DEFINITIONS: Dict[str, str] = {
    "Vegan": "Contains NO animal products whatsoever (no meat, fish, dairy, eggs, honey, gelatin).",
    "Vegetarian": "Contains NO meat, poultry, or fish/seafood. Dairy and eggs ARE allowed.",
    "Lacto vegetarian": "Contains NO meat, poultry, fish/seafood, or eggs. Dairy IS allowed.",
    "Ovo vegetarian": "Contains NO meat, poultry, fish/seafood, or dairy. Eggs ARE allowed.",
    "Pescatarian": (
        "Contains NO meat or poultry (chicken, beef, pork, etc.). "
        "Fish and seafood ARE allowed. Dairy and eggs ARE allowed."
    ),
    "Paleo": "Contains NO grains, legumes (beans, peanuts, soy), dairy, or refined sugar.",
    "Keto": (
        "Very low carbohydrate ingredients only. Contains NO grains, sugar, "
        "high-sugar fruits, or starchy vegetables (potatoes, corn)."
    ),
    "Mediterranean": (
        "Focus on plant-based foods, olive oil, and moderate protein. "
        "Processed/fast food is excluded."
    ),
    "Gluten-Free": (
        "Contains NO wheat, barley, rye, triticale, or malt. "
        "Oats are allowed only if certified gluten-free."
    ),
    "Grain-Free": "Contains NO grains at all (wheat, rice, corn, oats, barley, millet, etc.).",
}


def _normalize_yes_no(val: Any) -> str:
    s = str(val or "").strip().lower()
    if s in {"yes", "y", "true"}:
        return "yes"
    if s in {"no", "n", "false"}:
        return "no"
    return s


def _alias_model_name(model_name: str) -> str:
    """Apply simple alias mapping so user can pass shortcuts like gpt4o, gpt5-low, etc."""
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
    }
    return alias_map.get(model_name, model_name)


def run_diet_llm_batch(input_json: str, model_name: str) -> Dict[str, Dict[str, Any]]:
    """
    Run one LLM batch where each item checks a single diet type.

    Args:
        input_json: JSON string describing the dish and ingredients
                    (typically FoodLabelingInput.model_dump_json()).
        model_name: Base model name or alias (e.g., "gpt-4.1", "gpt4o-mini").

    Returns:
        Mapping diet_name -> {"result": "yes"/"no", "why": "<ingredient names or reason>"}.
    """
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable is not set.")

    chosen_model = _alias_model_name(model_name or "gpt-4o-mini")

    _llm_kwargs: Dict[str, Any] = {
        "model": chosen_model,
        "temperature": 0.1,
        "top_p": 1,
        "openai_api_key": api_key,
        "model_kwargs": {"response_format": {"type": "json_object"}},
    }
    if chosen_model == "gpt-5":
        _llm_kwargs["reasoning"] = {"effort": "low"}

    llm = ChatOpenAI(**_llm_kwargs)

    # Build 10 prompts (one per diet type), batched together
    message_batches = []
    diet_order = list(DIET_DEFINITIONS.keys())

    for diet_name in diet_order:
        diet_rule = DIET_DEFINITIONS[diet_name]
        system_prompt = (
            "You are an AI specialist in food and nutrition. You receive a structured list of "
            "ingredients for a food dish, provided as JSON.\n\n"
            f"Your task is to determine whether the dish IS compatible with the '{diet_name}' diet, "
            "based strictly on its ingredients.\n\n"
            "Diet rule (strict, no assumptions):\n"
            f"{diet_rule}\n\n"
            "Think carefully, but respond ONLY as a compact JSON object with this exact shape:\n"
            '{ "result": "yes" or "no", "why": "<ingredient name(s) that violate the diet or empty if yes>" }\n'
            "- 'result' MUST be exactly 'yes' or 'no' (lowercase).\n"
            "- If the dish is NOT compatible, 'why' MUST contain the name(s) of ingredient(s) "
            "that cause it to be incompatible.\n"
            "- If the dish is compatible, you MAY return an empty string for 'why'."
        )

        user_prompt = (
            "Here is the dish and its ingredients as JSON.\n"
            "Decide ONLY for this single diet type:\n"
            f"Diet: {diet_name}\n\n"
            f"Input JSON:\n{input_json}\n"
        )

        message_batches.append(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        )

    # Send all 10 diet checks in one batch call
    responses = llm.batch(message_batches)

    results: Dict[str, Dict[str, Any]] = {}
    for diet_name, resp in zip(diet_order, responses):
        raw_content = getattr(resp, "content", "") or ""
        # Some providers may return a list of content blocks; normalize to string
        if isinstance(raw_content, list):
            parts = []
            for block in raw_content:
                if isinstance(block, dict):
                    btype = block.get("type")
                    if btype in ("text", "output_text") and isinstance(block.get("text"), str):
                        parts.append(block["text"].strip())
                elif isinstance(block, str):
                    parts.append(block.strip())
            raw_text = "\n".join(p for p in parts if p)
        else:
            raw_text = str(raw_content).strip()

        parsed: Dict[str, Any]
        try:
            parsed = json.loads(raw_text)
        except Exception:
            # Fallback: non-JSON output → treat as unknown / no
            parsed = {"result": "no", "why": f"Unparseable model output: {raw_text[:200]}"}

        result_val = _normalize_yes_no(parsed.get("result"))
        why_val = parsed.get("why", "")
        results[diet_name] = {"result": result_val, "why": why_val}

    return results


async def detect_diets(input_data: FoodLabelingInput) -> Tuple[DietLabelingOutput, float]:
    """
    Determine compatible diets for a given dish, with Redis-based caching.

    - If a cached result exists for this exact input payload, return it.
    - Otherwise, call the diet_labeling_agent, cache the result, and return it.
    Also estimate and return the LLM model cost in USD.
    """
    # Build a stable cache key from the full payload (dish_name + ingredients)
    payload: dict[str, Any] = input_data.model_dump()
    cache_key = json.dumps(payload, sort_keys=True, ensure_ascii=False)

    # Get Redis client from shared vectordb state
    state = get_vectordb_state()
    redis_client_diet = state["redis_client_diet"]

    # Try cache first
    try:
        cached = redis_client_diet.get(cache_key)
    except Exception as e:
        logger.warning(f"Redis get failed in detect_diets: {e}")
        cached = None

    if cached:
        try:
            cached_data = json.loads(cached)
            output = DietLabelingOutput.model_validate(cached_data.get("labels", {}))
            model_cost_usd = float(cached_data.get("model_cost_usd", 0.0))
            logger.info(
                f"[COST] DietLabeling CACHE HIT dish={input_data.dish_name!r} "
                f"model_cost_usd={model_cost_usd:.6f}"
            )
            return output, model_cost_usd
        except Exception as e:
            logger.warning(f"Failed to parse cached diet labels, falling back to agent: {e}")

    # Not cached or cache invalid → call the LLM agent
    logger.info(f"[DIET] Cache miss for dish={input_data.dish_name!r}; calling diet LLM batch")

    # Read model name from config, fall back to agent's model if needed
    model_name = (DIET_LLM_MODEL or getattr(diet_labeling_agent, "model", "gpt-4.1"))
    input_json = input_data.model_dump_json()
    input_tokens = _estimate_tokens(input_json, model_name)
    # result = await Runner.run(
    #     diet_labeling_agent,
    #     input=input_json,
    # )
    # output = DietLabelingOutput.model_validate(result.final_output)
    # Run one batch with 10 prompts, each checking a single diet type
    diet_results = run_diet_llm_batch(input_json=input_json, model_name=model_name)
    # Log full per-diet results for debugging / audit
    try:
        logger.info(
            "[DIET] Raw diet_results for dish=%r model=%s: %s",
            input_data.dish_name,
            model_name,
            json.dumps(diet_results, ensure_ascii=False),
        )
    except Exception:
        logger.info("[DIET] Raw diet_results for dish=%r model=%s (unserializable)", input_data.dish_name, model_name)

    # Convert per-diet yes/no results into DietLabelingOutput (list of "[Diet]-Friendly")
    labels = []
    for diet_name, res in diet_results.items():
        if _normalize_yes_no(res.get("result")) == "yes":
            labels.append(f"{diet_name}")
    output = DietLabelingOutput(diet_labels=labels)

    # Estimate output tokens and cost (approximate)
    try:
        output_json = json.dumps(diet_results, ensure_ascii=False)
    except Exception:
        output_json = ""
    output_tokens = _estimate_tokens(output_json, model_name)
    model_cost_usd = _cost_for_ingredient_model(model_name, input_tokens, output_tokens)

    logger.info(
        f"[COST] DietLabeling model={model_name} "
        f"input_tokens={input_tokens} output_tokens={output_tokens} "
        f"cost_usd={model_cost_usd:.6f}"
    )

    # Store in cache for future requests
    try:
        cache_payload = {
            "labels": output.model_dump(),
            "model_cost_usd": float(model_cost_usd),
        }
        redis_client_diet.set(cache_key, json.dumps(cache_payload, ensure_ascii=False))
    except Exception as e:
        logger.warning(f"Redis set failed in detect_diets: {e}")

    return output, float(model_cost_usd)

