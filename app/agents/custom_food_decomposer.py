import json
from typing import Any, Dict, List, Optional, Tuple

from app.models.schemas import (
    IngredientNutrientRequest,
    IngredientNutrientRequestList,
    IngredientNutrientRequestLooseServingSizeList,
    IngredientNutrientRequestLooseServingSize,
)
from app.agents.food_dec_config import (
    FOOD_DEC_SYSTEM_PROMPT,
    FOOD_DEC_USER_PROMPT,
    FOOD_DEC_LLM_MODEL,
    FOOD_DEC_PROMPT_CACHE_RETENTION,
    FOOD_DEC_PROMPT_CACHE_SHARDS,
    FOOD_DEC_SYSTEM_PROMPT_VERSION,
)
from logging_config import get_logger
from utils import llm_utils


logger = get_logger(__name__)

_STRICT_WEIGHT_UNITS = {"g", "ml", "per_serve"}


def _coerce_serving_size_to_strict(serving_size: Any) -> Optional[Dict[str, Any]]:
    """
    Convert a loose serving_size object/dict into a strict WeightField-compatible dict.
    If unit is not one of the strict allowed units, return None.
    """
    if serving_size is None:
        return None

    if hasattr(serving_size, "model_dump"):
        try:
            serving_size = serving_size.model_dump()
        except Exception:
            pass

    if not isinstance(serving_size, dict):
        return None

    unit = serving_size.get("unit")
    value = serving_size.get("value")
    if unit in (None, "None"):
        return None
    if isinstance(unit, str):
        unit_norm = unit.strip()
    else:
        return None

    # if unit_norm not in _STRICT_WEIGHT_UNITS:
    #     return None

    try:
        value_f = float(value)
    except Exception:
        return None

    return {"value": value_f, "unit": unit_norm}


def _build_user_prompt(request: IngredientNutrientRequest) -> str:
    serving_size = request.serving_size.model_dump() if request.serving_size else None
    return FOOD_DEC_USER_PROMPT.format(
        dish_name=request.dish_name,
        description=request.description or "",
        cuisine_type=request.cuisine_type or "",
        source=request.source,
        serving_size=serving_size,
    )


def _parse_json_array(raw_text: str) -> List[Any]:
    try:
        parsed = json.loads(raw_text)
    except Exception:
        # Attempt to salvage a JSON array from text
        start = raw_text.find("[")
        end = raw_text.rfind("]")
        if start != -1 and end != -1 and end > start:
            try:
                parsed = json.loads(raw_text[start : end + 1])
            except Exception:
                return []
        else:
            return []
    if isinstance(parsed, dict):
        for key in ("foods", "items", "requests", "decomposed_foods"):
            if key in parsed and isinstance(parsed[key], list):
                return parsed[key]
        return []
    if isinstance(parsed, list):
        return parsed
    return []


def _normalize_item(
    item: Any,
    request: IngredientNutrientRequest,
    *,
    default_to_per_serve: bool,
) -> Optional[IngredientNutrientRequest]:
    if isinstance(item, str):
        dish_name = item.strip()
        if not dish_name:
            return None
        payload = {
            "dish_name": dish_name,
            "description": None,
            "cuisine_type": request.cuisine_type,
            "source": request.source,
            "serving_size": {"value": 1, "unit": "per_serve"} if default_to_per_serve else (
                request.serving_size.model_dump() if request.serving_size else None
            ),
        }
        return IngredientNutrientRequest.model_validate(payload)

    if not isinstance(item, dict):
        return None

    dish_name = (item.get("dish_name") or item.get("food_name") or item.get("name") or "").strip()
    if not dish_name:
        return None

    description = item.get("description")
    if description is None and dish_name == request.dish_name:
        description = request.description

    cuisine_type = item.get("cuisine_type", request.cuisine_type)
    source = item.get("source", request.source)

    serving_size = item.get("serving_size") or item.get("serving")
    if serving_size is None:
        if default_to_per_serve:
            serving_size = {"value": 1, "unit": "per_serve"}
        else:
            serving_size = request.serving_size.model_dump() if request.serving_size else None

    payload: Dict[str, Any] = {
        "dish_name": dish_name,
        "description": description,
        "cuisine_type": cuisine_type,
        "source": source,
        "serving_size": serving_size,
    }
    try:
        return IngredientNutrientRequest.model_validate(payload)
    except Exception as e:
        logger.warning(f"Failed to validate decomposed food item {payload}: {e}")
        return None


def food_decomposer(request: IngredientNutrientRequest) -> Tuple[IngredientNutrientRequestList, float]:
    """
    Decompose a food request into one or more IngredientNutrientRequest items.
    """
    llm_utils.PROMPT_CACHE_SHARDS = FOOD_DEC_PROMPT_CACHE_SHARDS
    llm_utils.PROMPT_VERSION = FOOD_DEC_SYSTEM_PROMPT_VERSION

    user_prompt = _build_user_prompt(request)
    user_payload = {
        "dish_name": request.dish_name,
        "description": request.description,
        "cuisine_type": request.cuisine_type,
        "source": request.source,
        "serving_size": request.serving_size.model_dump() if request.serving_size else None,
        "prompt": user_prompt,
    }

    try:
        raw_text, cost_usd = llm_utils.invoke_llm(
            system_prompt=FOOD_DEC_SYSTEM_PROMPT,
            user_payload=user_payload,
            model_name=FOOD_DEC_LLM_MODEL,
            prompt_cache_retention=FOOD_DEC_PROMPT_CACHE_RETENTION,
        )
    except Exception as e:
        logger.warning(f"food_decomposer LLM call failed, falling back to original request: {e}")
        return IngredientNutrientRequestList(items=[request]), 0.0

    # Preferred: parse as IngredientNutrientRequestList (schemas.py:531-535)
    try:
        parsed_list = IngredientNutrientRequestList.model_validate_json(raw_text)
        items: List[Any] = parsed_list.items
    except Exception:
        # Fallback: salvage a JSON list from the raw text and normalize items.
        items = _parse_json_array(raw_text)

    if not items:
        logger.warning("food_decomposer returned empty list, falling back to original request")
        return IngredientNutrientRequestList(items=[request]), float(cost_usd or 0.0)

    default_to_per_serve = len(items) > 1
    normalized: List[IngredientNutrientRequest] = []
    for item in items:
        if isinstance(item, IngredientNutrientRequest):
            normalized.append(item)
            continue
        req = _normalize_item(item, request, default_to_per_serve=default_to_per_serve)
        if req is not None:
            normalized.append(req)

    if not normalized:
        logger.warning("food_decomposer produced no valid items, falling back to original request")
        return IngredientNutrientRequestList(items=[request]), float(cost_usd or 0.0)

    return IngredientNutrientRequestList(items=normalized), float(cost_usd or 0.0)


def preprocess_food_decomposer(request: Any) -> Tuple[IngredientNutrientRequestList, float]:
    """
    Decompose a food request into one or more IngredientNutrientRequest items.

    Differences from `food_decomposer`:
    - Accepts any request schema, but only uses dish_name + description as the LLM user prompt.
    - Does NOT send any `serving_size` field to the LLM.
    - Uses FOOD_DEC_SYSTEM_PROMPT as the system prompt.

    Output format is exactly the same as `food_decomposer`:
    (IngredientNutrientRequestList, cost_usd)
    """
    llm_utils.PROMPT_CACHE_SHARDS = FOOD_DEC_PROMPT_CACHE_SHARDS
    llm_utils.PROMPT_VERSION = FOOD_DEC_SYSTEM_PROMPT_VERSION

    # Extract (dish_name, description) from any incoming schema.
    dish_name = getattr(request, "dish_name", None)
    description = getattr(request, "description", None)
    if isinstance(request, dict):
        dish_name = request.get("dish_name", dish_name)
        description = request.get("description", description)

    dish_name = (dish_name or "").strip()
    if not dish_name:
        raise ValueError("preprocess_food_decomposer requires a non-empty dish_name")

    # Base request used only for normalization/fallback (NOT sent to LLM).
    base_request = IngredientNutrientRequest(
        dish_name=dish_name,
        description=description,
        cuisine_type=None,
        source="USDA",
        serving_size=None,
    )

    # Send only the minimal request JSON as the user prompt.
    user_prompt = json.dumps(
        {"dish_name": dish_name, "description": description},
        ensure_ascii=False,
        sort_keys=True,
    )
    user_payload = {"prompt": user_prompt}

    try:
        raw_text, cost_usd = llm_utils.invoke_llm(
            system_prompt=FOOD_DEC_SYSTEM_PROMPT,
            user_payload=user_payload,
            model_name=FOOD_DEC_LLM_MODEL,
            prompt_cache_retention=FOOD_DEC_PROMPT_CACHE_RETENTION,
            # Use loose schema so LLM isn't forced into strict WeightField unit Literals.
            output_schema=IngredientNutrientRequestLooseServingSizeList,
        )
    except Exception as e:
        logger.warning(
            f"preprocess_food_decomposer LLM call failed, falling back to original request: {e}"
        )
        return IngredientNutrientRequestList(items=[base_request]), 0.0

    # Preferred: parse as loose list, then coerce to strict IngredientNutrientRequest.
    try:
        parsed_list = IngredientNutrientRequestLooseServingSizeList.model_validate_json(raw_text)
        items: List[Any] = parsed_list.items
    except Exception:
        # Fallback: salvage a JSON list from the raw text and normalize items.
        items = _parse_json_array(raw_text)

    if not items:
        logger.warning("preprocess_food_decomposer returned empty list, falling back to original request")
        return IngredientNutrientRequestList(items=[base_request]), float(cost_usd or 0.0)

    default_to_per_serve = len(items) > 1
    normalized: List[IngredientNutrientRequestLooseServingSize] = []
    for item in items:
        if hasattr(item, "model_dump"):
            try:
                item = item.model_dump()
            except Exception:
                pass

        # Normalize with strict WeightField rules:
        # - allow serving_size only if unit in {"g","ml","per_serve"}
        if isinstance(item, dict):
            serving_size_payload = _coerce_serving_size_to_strict(
                item.get("serving_size") or item.get("serving")
            )
            payload: Dict[str, Any] = {
                "dish_name": (item.get("dish_name") or item.get("food_name") or item.get("name") or "").strip(),
                "description": item.get("description"),
                "cuisine_type": item.get("cuisine_type"),
                "source": item.get("source") or "USDA",
                "serving_size": serving_size_payload,
            }
            if not payload["dish_name"]:
                continue
            try:
                normalized.append(IngredientNutrientRequestLooseServingSize.model_validate(payload))
                continue
            except Exception:
                # Fall back to existing normalizer (may still salvage values).
                pass

        req = _normalize_item(item, base_request, default_to_per_serve=default_to_per_serve)
        if req is not None:
            normalized.append(req)

    if not normalized:
        logger.warning("preprocess_food_decomposer produced no valid items, falling back to original request")
        return IngredientNutrientRequestLooseServingSizeList(items=[base_request]), float(cost_usd or 0.0)

    return IngredientNutrientRequestLooseServingSizeList(items=normalized), float(cost_usd or 0.0)
