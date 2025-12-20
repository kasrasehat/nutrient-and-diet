import json
import os
from typing import List, Optional, Tuple, Literal

import tiktoken
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from app.models.schemas import IngredientExtractionOutput, IngredientNutrientRequest, ServeSize
from RAG.rag_system import get_vectordb_state
from logging_config import get_logger


logger = get_logger(__name__)

# Approximate USD prices per 1M tokens (update to match your account)
_INGREDIENT_MODEL_PRICING = {
    "gpt-4o-mini": {"input_per_million": 0.15, "output_per_million": 0.60},
    "gpt-4.1": {"input_per_million": 5.0, "output_per_million": 15.0},
    "gpt-4o": {"input_per_million": 5.0, "output_per_million": 15.0},
    "gpt-5": {"input_per_million": 5.0, "output_per_million": 15.0},
    "gpt-5-1": {"input_per_million": 5.0, "output_per_million": 15.0},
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
    cache_key = json.dumps(request_payload, sort_keys=True)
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

    _llm_kwargs = {
        "model": chosen_model,
        "temperature": 0,
        "api_key": openai_api_key,
    }

    if chosen_model in ["gpt-5", "gpt-5-1"]:
        _llm_kwargs["reasoning"] = {"effort": "low"}

    model = ChatOpenAI(**_llm_kwargs)

    # Configure model with structured output
    structured_llm = model.with_structured_output(IngredientExtractionOutput)

    # Construct the prompt
    # prompt = f"""
    # You are a culinary AI agent that receives a food dish name and returns a structured list of ingredients, each with estimated amounts and units per **100g**.

    # Input:
    # Dish Name: {request.dish_name}
    # Description: {request.description or "N/A"}
    # Cuisine Type: {request.cuisine_type or "N/A"}

    # Task:
    # 1. Generate a list of ingredients commonly used in the dish, including estimated **amounts** and **units per 100g of the dish**.
    # 2. Use the cuisine type and description to infer appropriate ingredients, preparation styles, and cooking method.
    # 3. Keep amounts realistic and ensure units are provided where possible.
    # 4. Normalize the `name` to the base ingredient without prep adjectives (e.g., "onion", not "chopped onion").
    # 5. if the ingredient's cook method is provided, provide name with cook method. for example: "chicken breast, grilled" or "tomato, boiled" except for the ingredients that are raw.

    # Output must strictly conform to the IngredientExtractionOutput schema.
    # """
    # Human-readable portion/serving description for the LLM
    if request.serving_size is not None:
        portion_desc = f"{request.serving_size.value}{request.serving_size.unit} for one person"
    else:
        portion_desc = "per serve for one person"

    prompt = f"""
                You are a culinary AI agent that receives a food dish name and returns a structured list of ingredients, each with estimated amounts and units per **100 g of the final dish** by default, or per the explicitly requested portion size when provided.

                Input:
                - Dish Name: {request.dish_name}
                - Description: {request.description or "N/A"}
                - Cuisine Type: {request.cuisine_type or "N/A"}
                - Requested portion size: {portion_desc}

                Your goals:
                1. First, classify the input into one of two categories:

                a) **Standardized / single-item food** that typically appears in nutrient databases (like USDA/FDC) as its own entry, including:
                    - Branded commercial products: "7up", "Coca-Cola", "Pepsi", "Sprite", "Nutella", "Red Bull", etc.
                    - Generic commercial/packaged items: sauces, dips, spreads, dressings, drinks, and similar, for example:
                        - "hummus"
                        - "ketchup"
                        - "mayonnaise"
                        - "soy sauce"
                        - "pesto"
                        - "tahini"
                        - "peanut butter"
                        - "ranch dressing"
                        - "chocolate syrup"
                        - "cola"
                    - Also variants that clearly refer to the standard product, e.g. "hummus, commercial", "ketchup, tomato", "soy sauce, reduced sodium", etc.

                b) **Recipe-style dish** that is normally prepared from multiple ingredients (e.g., "chicken curry", "Caesar salad", "spaghetti bolognese", "grilled chicken sandwich").

                Heuristics:
                - If the name is a short noun phrase that commonly exists as a ready-made packaged food (e.g., "hummus", "ketchup", "mayonnaise"), prefer category (a).
                - If the user explicitly mentions "homemade", "my recipe", or lists components in the description, treat it as a recipe-style dish (category (b)), even if it could also exist as a packaged product (e.g., "homemade hummus" → recipe-style).

                2. If it is a **standardized / single-item food** (category a):
                - **Do NOT decompose it** into internal components like water, sugar, chickpeas, oil, etc.
                - Treat the entire food as a **single ingredient**.
                - it is important within sub_ingredient decompose it into the base ingredients and the cook method.
                - Use the dish name itself (normalized only for casing/formatting) as the ingredient name.
                - When a requested portion size is provided:
                    - If unit is "per_serve" (or similar), infer a typical serving size from standards for that product (e.g., ~330 ml for a standard cola can) and base the ingredient `amount`/`unit` on that serving.
                    - If a numeric value and unit are given (e.g., "300 g", "500 ml"), treat the ingredient list as describing exactly that much of the product.
                - If no portion size is provided, assume 100 g of the product as the base.
                - Example behavior:
                    - Dish: "7up" → ingredients: [{{"name": "7up", "amount": 100.0, "unit": "g", "sub_ingredients": [{{"name": "suger", "amount": 100.0, "unit": "g"}}...]}}]
                    - Dish: "Coca-Cola" → ingredients: [{{"name": "Coca-Cola", "amount": 100.0, "unit": "g", "sub_ingredients": [{{"name": "carbonated water", "amount": 65.0, "unit": "g"}}...,]}}]
                - In this case, you are **only mapping the product name**, not reconstructing a recipe.
                - The ingredient list will usually contain **exactly one ingredient** for such items.
                - Within sub_ingredient decompose it into the base ingredients and the cook method. for example: "hummus, commercial" → ingredients: [{{"name": "hummus", "amount": 100.0, "unit": "g", "sub_ingredients": [{{"name": "chickpeas", "amount": 45.0, "unit": "g"}}...]}}]
                - For standardized products (category a), the ingredient list usually contains **exactly one ingredient** representing the product itself while decomposing it into sub_ingredients. for example: "ketchup, commercial" → ingredients: [{{"name": "ketchup", "amount": 100.0, "unit": "g", "sub_ingredients": [{{"name": "tomato", "amount": 45.0, "unit": "g"}}...]}}]
                - "pizza, commercial" → ingredients: [{{"name": "pizza", "amount": 100.0, "unit": "g", "sub_ingredients": [{{"name": "cheese", "amount": 45.0, "unit": "g"}}..., {{"name": "tomato", "amount": 45.0, "unit": "g"}}...]}}]

                3. If it is a **recipe-style dish** (category b):
                - Generate a list of ingredients commonly used in the dish.
                - By default, for each ingredient, estimate the **amount per 100 g of the final dish** and provide a unit (preferably "g" or "ml" where applicable).
                - If a requested portion size is provided for the dish, you may instead treat the ingredient amounts as describing that portion size, while still keeping them internally consistent.
                - Use the cuisine type, description, and requested portion size (if any) to infer appropriate ingredients, preparation styles, and (if helpful) cooking methods.
                - Keep amounts realistic and consistent so that the sum of ingredient amounts is roughly **100 g** of the final dish when no explicit portion is given, or roughly equal to the requested portion size otherwise.
                - The sum of sub-ingredients amounts should be exactly same as the amount of the parent ingredient.

                Normalization rules:
                - Normalize the `name` to the **base ingredient** without prep adjectives, unless the cooking method is important:
                    - Use "onion" instead of "chopped onion"
                    - Use "tomato" instead of "diced tomato"
                - Impostant: It is important to capture the cooking method for a non-raw ingredient and append it to food name after a comma. for example:
                    - "chicken breast, grilled"
                    - "tomato, boiled"
                    - "tomato, simmered"
                    - "meat, roasted"
                - For ingredients that are raw, just use the base name (e.g., "onion", "tomato", "cucumber").

                4. General rules:
                - **Never** invent decomposition for clearly branded or generic standardized products that appear as atomic entries in nutrient databases (soft drinks, many sauces, dips, spreads, yogurts, and ready-made items like hummus, ketchup, mayonnaise, soy sauce, etc.).
                - Only decompose when the input clearly refers to a **dish/recipe** rather than a standardized item, or when the user explicitly indicates it’s homemade.
                - For multi-ingredient home-style dishes, focus on **typical recipe composition**, not rare variations.
                - Use realistic ingredient lists (avoid extremely long or exotic lists unless clearly justified by the dish).
                - Avoid vague names like "spices" or "seasonings" unless absolutely necessary; prefer explicit ingredients such as "cumin", "black pepper", "paprika", etc., when they are clearly typical.
                - if there is water in the ingredient list, its cook method is "".

                Output:
                - Output must strictly conform to the `IngredientExtractionOutput` schema.
                - Ensure that:
                - `dish_name` is set appropriately.
                - `ingredients` is a list of ingredient objects with valid `name`, `amount`, and `unit` where possible.
                - For standardized products (category a), the ingredient list usually contains **exactly one ingredient** representing the product itself while decomposing it into sub_ingredients.
                - If the ingredient's cook method is provided, provide name with cook method. for example: "chicken breast, grilled" or "tomato, boiled" except for the ingredients that are raw.
                - If the serving size is per serve for one person, then the amount should be the standard amount for one person. for example: "7up, per serve for one person" → serving size: 330 ml or "pizza, per serve for one person" → serving size: 300 g
                - within sub_ingredient decompose it into the very base ingredients and the cook method. for example: "hummus, commercial" → ingredients: [{{"name": "hummus", "amount": 100.0, "unit": "g", "sub_ingredients": [{{"name": "chickpeas", "amount": 45.0, "unit": "g"}}...]}}]
                - for simple ingredients, you should not decompose it into sub_ingredients. for example: "onion" → ingredients: [{{"name": "onion", "amount": 100.0, "unit": "g"}}...] or black pepper, or flour, etc. if sub_ingredients is same as ingredient name, then set sub_ingredients to null.
                - when decomposing a composite ingredient, you should not decompose it into nutrients, minerals, vitamins, etc.
                - for ingredients give details about the ingredient in the name. for example: "oil" → can be "vegetable oil" or "olive oil" or "canola oil" or "peanut oil", etc. or you can say "yogurt, plain" or "yogurt, vanilla" or "yogurt, soy", etc.

                Remember:
                - The main purpose is to provide a clean mapping from the dish to ingredients and mapping ingredients to sub_ingredients, while preserving standardized foods (like 7up and hummus) as atomic single-ingredient items that match nutrient databases, also for these single-ingredient items, you should decompose it into sub_ingredients.
                """

    # Estimate input tokens
    input_tokens = _estimate_tokens(prompt, chosen_model)

    # Invoke the model
    result: IngredientExtractionOutput = structured_llm.invoke(prompt)

    # Estimate output tokens based on the structured result JSON
    try:
        result_json = result.model_dump_json()
    except Exception:
        result_json = ""
    output_tokens = _estimate_tokens(result_json, chosen_model)

    cost_usd = _cost_for_ingredient_model(chosen_model, input_tokens, output_tokens)
    cost_message = f"""[COST] IngredientExtraction model={chosen_model}
            input_tokens={input_tokens} output_tokens={output_tokens}
            cost_usd={cost_usd:.6f}"""
    logger.info(cost_message)

    cached_results = {"result": result_json, "cost_usd": str(cost_usd)}
    redis_client_ingredient.hmset(cache_key, cached_results)

    return result, cost_usd
