import json
from typing import Any
from agents import Runner
from app.agents.labeling_agent import diet_labeling_agent
from app.models.schemas import FoodLabelingInput, DietLabelingOutput
from RAG.rag_system import get_vectordb_state
from logging_config import get_logger


logger = get_logger(__name__)


async def detect_diets(input_data: FoodLabelingInput) -> DietLabelingOutput:
    """
    Determine compatible diets for a given dish, with Redis-based caching.

    - If a cached result exists for this exact input payload, return it.
    - Otherwise, call the diet_labeling_agent, cache the result, and return it.
    """
    # Build a stable cache key from the full payload (dish_name + ingredients)
    payload: dict[str, Any] = input_data.model_dump()
    cache_key = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    # "diet_labels:" + json.dumps(payload, sort_keys=True, ensure_ascii=False)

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
            return DietLabelingOutput.model_validate(cached_data)
        except Exception as e:
            logger.warning(f"Failed to parse cached diet labels, falling back to agent: {e}")

    # Not cached or cache invalid → call the LLM agent
    logger.info(f"[DIET] Cache miss for dish={input_data.dish_name!r}; calling diet_labeling_agent")
    result = await Runner.run(
        diet_labeling_agent,
        input=input_data.model_dump_json(),
    )
    output = DietLabelingOutput.model_validate(result.final_output)

    # Store in cache for future requests
    try:
        redis_client_diet.set(cache_key, json.dumps(output.model_dump(), ensure_ascii=False))
    except Exception as e:
        logger.warning(f"Redis set failed in detect_diets: {e}")

    return output


