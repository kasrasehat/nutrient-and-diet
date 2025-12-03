import json
from typing import Any, Tuple
from agents import Runner
from app.agents.labeling_agent import diet_labeling_agent
from app.agents.custom_ingred_find import _estimate_tokens, _cost_for_ingredient_model
from app.models.schemas import FoodLabelingInput, DietLabelingOutput
from RAG.rag_system import get_vectordb_state
from logging_config import get_logger


logger = get_logger(__name__)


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
    logger.info(f"[DIET] Cache miss for dish={input_data.dish_name!r}; calling diet_labeling_agent")

    model_name = getattr(diet_labeling_agent, "model", "gpt-4.1")
    input_json = input_data.model_dump_json()
    input_tokens = _estimate_tokens(input_json, model_name)

    result = await Runner.run(
        diet_labeling_agent,
        input=input_json,
    )
    output = DietLabelingOutput.model_validate(result.final_output)

    # Estimate output tokens and cost
    try:
        output_json = output.model_dump_json()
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

