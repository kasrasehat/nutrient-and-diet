import json
import os
from typing import Any, Dict, List, Tuple

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from app.agents.allergen_config import ALLERGEN_LLM_MODEL
from app.agents.custom_allergen_find import ALLERGEN_KEYWORDS, _sanitize_allergen_id
from app.agents.custom_ingred_find import _estimate_tokens, _cost_for_ingredient_model
from RAG.rag_system import get_vectordb_state
from logging_config import get_logger

logger = get_logger(__name__)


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


def run_allergen_llm_batch(
    dish_name: str,
    ingredients: List[str],
    model_name: str,
) -> Dict[str, Dict[str, Any]]:
    """
    Run one LLM batch where each item checks a single allergen group.

    Returns:
        Mapping allergen_id -> {"result": "yes"/"no", "evidence": [<ingredient names>]}.
    """
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable is not set.")

    chosen_model = _alias_model_name(model_name or "gpt-4o-mini")

    _llm_kwargs: Dict[str, Any] = {
        "model": chosen_model,
        "temperature": 0,
        "top_p": 1,
        "openai_api_key": api_key,
        "model_kwargs": {"response_format": {"type": "json_object"}},
    }
    if chosen_model == "gpt-5":
        _llm_kwargs["reasoning"] = {"effort": "low"}

    llm = ChatOpenAI(**_llm_kwargs)

    allergen_order = list(ALLERGEN_KEYWORDS.keys())
    message_batches = []

    # Note: these are samples only; the model must generalize beyond these examples.
    for allergen_id in allergen_order:
        sample_keywords = ALLERGEN_KEYWORDS.get(allergen_id, [])
        samples_text = ", ".join(sample_keywords[:30])  # keep prompt bounded

        system_prompt = (
            "You are an AI specialist in food ingredients and allergen detection.\n\n"
            "You will receive a dish name and a list of ingredients.\n"
            f"Your task is to determine whether the dish CONTAINS the allergen group '{allergen_id}'.\n\n"
            "Important:\n"
            "- The keyword list you see below is ONLY a SMALL SAMPLE for this allergen group; "
            "there are many more ingredients that can belong to each allergen group.\n"
            "- Be strict and avoid assumptions: decide only from the provided ingredients.\n"
            "- If result is 'yes', you MUST include at least one evidence ingredient from the provided list.\n"
            "- Evidence MUST be copied exactly from the provided ingredient strings (no paraphrasing, no new items).\n\n"
            f"Sample keywords for '{allergen_id}' (NOT exhaustive): {samples_text}\n\n"
            "Respond ONLY as a compact JSON object with this exact shape:\n"
            '{ "result": "yes" or "no", "evidence": ["<ingredient string from input>", "..."] }\n'
            "- 'result' MUST be exactly 'yes' or 'no' (lowercase).\n"
            "- If 'result' is 'no', 'evidence' MUST be an empty array.\n"
            "- If 'result' is 'yes', 'evidence' MUST contain ingredients' strings from the input that support the decision."
        )

        user_prompt = (
            "Check ONLY this single allergen group.\n"
            f"Allergen group: {allergen_id}\n"
            f"Dish name: {dish_name}\n\n"
            "Ingredients (one per line):\n"
            + "\n".join(f"- {ing}" for ing in ingredients)
        )

        message_batches.append(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        )

    responses = llm.batch(message_batches)

    results: Dict[str, Dict[str, Any]] = {}
    for allergen_id, resp in zip(allergen_order, responses):
        raw_content = getattr(resp, "content", "") or ""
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
            parsed = {"result": "no", "evidence": []}

        result_val = _normalize_yes_no(parsed.get("result"))
        evidence_val = parsed.get("evidence", [])
        if not isinstance(evidence_val, list):
            evidence_val = []
        # Ensure evidence strings
        evidence_val = [str(x) for x in evidence_val if str(x).strip()]

        # Enforce consistency
        if result_val != "yes":
            result_val = "no"
            evidence_val = []

        results[allergen_id] = {"result": result_val, "evidence": evidence_val}

    return results


def _clean_evidence_item(s: Any) -> str:
    """
    Normalize model-provided evidence strings so we can map them back to the exact
    ingredient strings from input (models sometimes add bullets/quotes).
    """
    text = str(s or "").strip()
    if not text:
        return ""
    # common bullet prefixes
    for prefix in ("- ", "* ", "• "):
        if text.startswith(prefix):
            text = text[len(prefix) :].strip()
    # surrounding quotes
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        text = text[1:-1].strip()
    return text.strip()


def _map_evidence_to_ingredients(
    evidence: List[Any],
    ingredients: List[str],
) -> List[str]:
    """
    Map model evidence strings to the exact ingredient strings from `ingredients`.
    Prefers exact match; falls back to case-insensitive and substring matching.
    """
    if not ingredients:
        return []

    # Build lookup tables
    exact_set = {i for i in ingredients}
    lower_map: Dict[str, str] = {i.lower(): i for i in ingredients}

    mapped: List[str] = []
    for raw in evidence or []:
        cleaned = _clean_evidence_item(raw)
        if not cleaned:
            continue

        # 1) exact
        if cleaned in exact_set:
            mapped.append(cleaned)
            continue

        # 2) case-insensitive exact
        lowered = cleaned.lower()
        if lowered in lower_map:
            mapped.append(lower_map[lowered])
            continue

        # 3) substring match against input ingredient strings (case-insensitive)
        # pick the shortest match to avoid grabbing long ingredient lines when a short one exists
        candidates = [i for i in ingredients if lowered in i.lower()]
        if candidates:
            candidates.sort(key=len)
            mapped.append(candidates[0])
            continue

    # de-dupe while preserving order
    seen = set()
    out: List[str] = []
    for m in mapped:
        if m not in seen:
            seen.add(m)
            out.append(m)
    return out


def _fallback_evidence_from_samples(allergen_id: str, ingredients: List[str]) -> List[str]:
    """
    If the model says 'yes' but evidence can't be mapped, pick evidence from the
    provided ingredients using the (sample) keyword list for that allergen group.
    This stays consistent with: evidence must come from the provided ingredients.
    """
    if not ingredients:
        return []

    norm_ingredients = [(ing, ing.lower()) for ing in ingredients]
    keywords = ALLERGEN_KEYWORDS.get(allergen_id, []) or []
    norm_keywords = [str(k).strip().lower() for k in keywords if str(k).strip()]

    matches: List[str] = []
    for original, ing_l in norm_ingredients:
        if allergen_id.replace("_", " ") in ing_l or allergen_id in ing_l:
            matches.append(original)
            continue
        if any(k in ing_l for k in norm_keywords):
            matches.append(original)

    # de-dupe and cap
    seen = set()
    out: List[str] = []
    for m in matches:
        if m not in seen:
            seen.add(m)
            out.append(m)
        if len(out) >= 5:
            break
    return out


async def detect_allergens_llm(
    dish_name: str,
    ingredients: List[str],
    model_name: str | None = None,
) -> Tuple[Dict[str, Any], float]:
    """
    LLM-based allergen detection with Redis caching.

    Output format MUST match the rule-based detector:
      {
        "allergens": [ ... ],
        "details": [{"allergen": "<allergen_id>", "ingredient": "<original ingredient>"} ...]
      }
    """
    cleaned_ingredients = [str(i).strip() for i in (ingredients or []) if str(i).strip()]
    if not cleaned_ingredients:
        return {"allergens": [], "details": []}, 0.0

    # Stable cache key (order-independent ingredients for better cache hits)
    payload = {
        "dish_name": str(dish_name or "").strip(),
        "ingredients": sorted(cleaned_ingredients),
        "model_name": _alias_model_name((model_name or ALLERGEN_LLM_MODEL).strip() or ALLERGEN_LLM_MODEL),
    }
    cache_key = json.dumps(payload, sort_keys=True, ensure_ascii=False)

    state = get_vectordb_state()
    redis_client_allergen = state["redis_client_allergen"]

    try:
        cached = redis_client_allergen.get(cache_key)
    except Exception as e:
        logger.warning(f"Redis get failed in detect_allergens_llm: {e}")
        cached = None

    if cached:
        try:
            cached_data = json.loads(cached)
            detection = cached_data.get("detection") or {"allergens": [], "details": []}
            model_cost_usd = float(cached_data.get("model_cost_usd", 0.0))
            return detection, model_cost_usd
        except Exception as e:
            logger.warning(f"Failed to parse cached allergen detection, falling back to LLM: {e}")

    chosen_model = payload["model_name"]
    input_json = json.dumps(
        {"dish_name": payload["dish_name"], "ingredients": payload["ingredients"]},
        ensure_ascii=False,
    )
    input_tokens = _estimate_tokens(input_json, chosen_model)

    logger.info(f"[ALLERGEN] Cache miss for dish={dish_name!r}; calling allergen LLM batch")
    batch_results = run_allergen_llm_batch(
        dish_name=payload["dish_name"],
        ingredients=payload["ingredients"],
        model_name=chosen_model,
    )

    # Convert LLM per-allergen outputs into the exact rule-based output format
    detected_allergens: set[str] = set()
    details: List[Dict[str, Any]] = []

    ingredient_set = {i for i in payload["ingredients"]}  # exact-match enforcement

    for allergen_id, res in batch_results.items():
        if _normalize_yes_no(res.get("result")) != "yes":
            continue

        raw_evidence = res.get("evidence") or []
        if not isinstance(raw_evidence, list):
            raw_evidence = []

        # Prefer mapping model-provided evidence back to exact input ingredients.
        evidence = _map_evidence_to_ingredients(raw_evidence, payload["ingredients"])

        # Fallback: derive evidence from sample keywords, but ALWAYS from provided ingredients.
        if not evidence:
            evidence = _fallback_evidence_from_samples(allergen_id, payload["ingredients"])

        # If still nothing, skip adding a label (can't justify "Contains_*" without evidence)
        if not evidence:
            continue

        for original_ing in evidence:
            # safety: ensure evidence always comes from the provided list
            if original_ing not in ingredient_set:
                continue
            sanitized_original_ing = _sanitize_allergen_id(original_ing)
            if sanitized_original_ing != allergen_id:
                name = "Contains " + allergen_id + " (" + sanitized_original_ing + ")"
            else:
                name = "Contains " + sanitized_original_ing

            if name not in detected_allergens:
                detected_allergens.add(name)
                details.append({"allergen": allergen_id, "ingredient": original_ing})

    detection = {
        "allergens": sorted(detected_allergens),
        "details": details,
    }

    # Estimate output cost (approximate)
    try:
        output_json = json.dumps(batch_results, ensure_ascii=False)
    except Exception:
        output_json = ""
    output_tokens = _estimate_tokens(output_json, chosen_model)
    model_cost_usd = _cost_for_ingredient_model(chosen_model, input_tokens, output_tokens)

    # Cache for future requests
    try:
        cache_payload = {
            "detection": detection,
            "model_cost_usd": float(model_cost_usd),
        }
        redis_client_allergen.set(cache_key, json.dumps(cache_payload, ensure_ascii=False))
    except Exception as e:
        logger.warning(f"Redis set failed in detect_allergens_llm: {e}")

    return detection, float(model_cost_usd)


