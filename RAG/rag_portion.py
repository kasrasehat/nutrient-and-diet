import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import os
import regex as re
import numpy as np
import redis
from PIL import Image
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores.utils import filter_complex_metadata
from langchain_community.retrievers.bm25 import BM25Retriever


# ---- Added imports for Monta embedder ----
from typing import Optional
import yaml  # type: ignore
import sys as _sys
from pathlib import Path as _Path
import ast
from langchain_core.messages import SystemMessage, HumanMessage
import sys
# Ensure project root (where logging_config.py lives) is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
    
from logging_config import get_logger
from RAG.rag_system import (
    _reset_rag_cost_state,
    _estimate_tokens,
    _add_rag_embedding_usage,
    _add_rag_llm_usage,
    load_environment,
    clean_json_string,
    OpenAITextEmbeddings,
    get_vectordb_state,
    find_similar_text_by_vector_via_state,
    _mmr_search_by_vector
)

logger = get_logger(__name__)

# Initialize environment loading
load_environment()




def llm_as_convertor(model_name: str, ingredient: str, unit: str) -> float:
    """
    Use LLM to determine the conversion factor from a given unit to grams for a specific ingredient.
    Returns the factor to multiply the weight in the given unit to get grams.
    """
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not api_key:
        logger.warning("[LLM_CONVERTOR] OPENAI_API_KEY not set; falling back to 1.0")
        return 1.0

    # Use the same alias mapping convention
    alias_map = {
        "gpt40": "gpt-4o", "gpt-40": "gpt-4o", "gpt4o": "gpt-4o",
        "gpt4o-mini": "gpt-4o-mini", "gpt-4o-mini": "gpt-4o-mini",
        "gpt5-low": "gpt-5", "gpt5-medium": "gpt-5", "gpt5-high": "gpt-5",
        "gpt5-nano": "gpt-5-nano", "gpt-5-nano": "gpt-5-nano",
        "gpt5-1": "gpt-5-1",
    }
    chosen_model = alias_map.get(model_name, model_name)

    _llm_kwargs = {
        "model": chosen_model,
        "temperature": 0.1,
        "openai_api_key": api_key,
        "model_kwargs": {"response_format": {"type": "json_object"}},
    }
    if chosen_model in ["gpt-5", "gpt-5-1"]:
        _llm_kwargs["reasoning"] = {"effort": "low"}

    llm = ChatOpenAI(**_llm_kwargs)

    system_instructions = """
    You are an expert in food measurements and nutrition science.
    Your task is to determine the conversion factor from a given unit to grams for a specific ingredient.

    Rules:
    - Consider the density and typical characteristics of the specific ingredient
    - For liquids (water, milk, juices, oils): use volume-based conversions
      - 1 cup = 240 grams (for most liquids)
      - 1 tablespoon (tbsp) = 15 grams
      - 1 teaspoon (tsp) = 5 grams
      - 1 gallon (gal) = 3785 grams
    - For solids (flour, sugar, nuts): use weight-based conversions
      - 1 cup = varies by ingredient (e.g., flour: ~120-130g, sugar: ~200g, nuts: ~150g)
      - 1 tablespoon (tbsp) = varies by ingredient
      - 1 teaspoon (tsp) = varies by ingredient
    - Common conversions:
      - 1 ounce (oz) = 28 grams
      - 1 pound (lb) = 453 grams
      - 1 pinch = 0.5 grams
      - 1 handful = 50 grams (approximate)
      - 1 sachet = 1 gram (approximate)
      - 1 grain = 0.065 grams
    - Use ingredient-specific knowledge for accurate conversions

    Output format:
    - Return ONLY a JSON object with exactly one key: "factor"
    - "factor" must be a number representing grams per unit
    - Do NOT include any additional keys, explanations, text, or formatting.
    """

    prompt = (
        system_instructions
        + "\n\n"
        + f'Ingredient: "{ingredient}"\n'
        + f'Unit: "{unit}"\n\n'
        + 'Return JSON: {"factor": <number>}'
    )

    try:
        response = llm.invoke([
            {"role": "system", "content": system_instructions},
            {"role": "user", "content": prompt}
        ])

        # Extract token usage metadata if available
        in_tok = out_tok = 0
        usage_meta = getattr(response, "usage_metadata", None)
        if isinstance(usage_meta, dict):
            in_tok = int(usage_meta.get("input_tokens") or usage_meta.get("prompt_tokens") or 0)
            out_tok = int(usage_meta.get("output_tokens") or usage_meta.get("completion_tokens") or 0)
        else:
            resp_meta = getattr(response, "response_metadata", None)
            if isinstance(resp_meta, dict):
                token_usage = resp_meta.get("token_usage") or resp_meta.get("usage") or {}
                if isinstance(token_usage, dict):
                    in_tok = int(token_usage.get("input_tokens") or token_usage.get("prompt_tokens") or 0)
                    out_tok = int(token_usage.get("output_tokens") or token_usage.get("completion_tokens") or 0)

        raw_content = getattr(response, "content", "") or ""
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

        parsed = json.loads(raw_text)
        factor = float(parsed.get("factor", 1.0))

        # Record LLM cost
        if in_tok or out_tok:
            batch_cost = _add_rag_llm_usage(chosen_model, in_tok, out_tok)
            logger.info(
                f"[LLM_CONVERTOR COST] model={chosen_model} "
                f"input_tokens={in_tok} output_tokens={out_tok} "
                f"cost_usd={batch_cost:.6f}"
            )

        logger.info(f"[LLM_CONVERTOR] '{ingredient}' unit '{unit}' -> {factor} grams/unit")
        return factor

    except Exception as e:
        logger.warning(f"[LLM_CONVERTOR] Failed to convert '{ingredient}' unit '{unit}': {e}; falling back to 1.0")
        return 1.0


def llm_batch_convertor(
    model_name: str,
    ingredient_unit_pairs: List[Dict[str, str]],
) -> tuple[List[float], float]:
    """
    Batch version of llm_as_convertor. Process multiple ingredient-unit pairs in one LLM call.
    Returns (conversion_factors, batch_cost_usd) in the same order as input pairs.
    """
    if not ingredient_unit_pairs:
        return [], 0.0

    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not api_key:
        logger.warning("[LLM_BATCH_CONVERTOR] OPENAI_API_KEY not set; falling back to 1.0 for all")
        return [1.0] * len(ingredient_unit_pairs), 0.0

    # Use the same alias mapping convention
    alias_map = {
        "gpt40": "gpt-4o", "gpt-40": "gpt-4o", "gpt4o": "gpt-4o",
        "gpt4o-mini": "gpt-4o-mini", "gpt-4o-mini": "gpt-4o-mini",
        "gpt5-low": "gpt-5", "gpt5-medium": "gpt-5", "gpt5-high": "gpt-5",
        "gpt5-nano": "gpt-5-nano", "gpt-5-nano": "gpt-5-nano",
        "gpt5-1": "gpt-5-1",
    }
    chosen_model = alias_map.get(model_name, model_name)

    _llm_kwargs = {
        "model": chosen_model,
        "temperature": 0.1,
        "openai_api_key": api_key,
        "model_kwargs": {"response_format": {"type": "json_object"}},
    }
    if chosen_model in ["gpt-5", "gpt-5-1"]:
        _llm_kwargs["reasoning"] = {"effort": "low"}

    llm = ChatOpenAI(**_llm_kwargs)

    system_instructions = """
    You are an expert in food measurements and nutrition science.
    Your task is to determine the conversion factor from a given unit to grams for a specific ingredient.

    Rules:
    - Consider the density and typical characteristics of the specific ingredient
    - For liquids (water, milk, juices, oils): use volume-based conversions
      - 1 cup = 240 grams (for most liquids)
      - 1 tablespoon (tbsp) = 15 grams
      - 1 teaspoon (tsp) = 5 grams
      - 1 gallon (gal) = 3785 grams
    - For solids (flour, sugar, nuts): use weight-based conversions
      - 1 cup = varies by ingredient (e.g., flour: ~120-130g, sugar: ~200g, nuts: ~150g)
      - 1 tablespoon (tbsp) = varies by ingredient
      - 1 teaspoon (tsp) = varies by ingredient
    - Common conversions:
      - 1 ounce (oz) = 28 grams
      - 1 pound (lb) = 453 grams
      - 1 pinch = 0.5 grams
      - 1 handful = 50 grams (approximate)
      - 1 sachet = 1 gram (approximate)
      - 1 grain = 0.065 grams
    - Use ingredient-specific knowledge for accurate conversions
    -unusual units: for unusual units, return the most appropriate conversion factor. for example: "pizza" -> 760 grams, "onion" -> ... grams
    do not return zero for unusual units. try to find the most appropriate conversion factor.

    Output format:
    - Return ONLY a JSON object with exactly one key: "factor"
    - "factor" must be a number representing grams per unit
    - Do NOT include any additional keys, explanations, text, or formatting.
    """

    # Create message batches - one for each ingredient-unit pair
    message_batches = []
    for pair in ingredient_unit_pairs:
        ingredient = pair.get("ingredient", "")
        unit = pair.get("unit", "")
        user_content = f'Ingredient: "{ingredient}"\nUnit: "{unit}"\n\nReturn JSON: {{"factor": <number>}}'
        message_batches.append([
            {"role": "system", "content": system_instructions},
            {"role": "user", "content": user_content}
        ])

    try:
        # llm.batch sends them in one go (or manages concurrency)
        responses = llm.batch(message_batches)

        # Track total token usage for this batch
        total_input_tokens = 0
        total_output_tokens = 0

        factors = []
        for q_idx, resp in enumerate(responses):
            # Extract token usage metadata if available
            in_tok = out_tok = 0
            usage_meta = getattr(resp, "usage_metadata", None)
            if isinstance(usage_meta, dict):
                in_tok = int(usage_meta.get("input_tokens") or usage_meta.get("prompt_tokens") or 0)
                out_tok = int(usage_meta.get("output_tokens") or usage_meta.get("completion_tokens") or 0)
            else:
                resp_meta = getattr(resp, "response_metadata", None)
                if isinstance(resp_meta, dict):
                    token_usage = resp_meta.get("token_usage") or resp_meta.get("usage") or {}
                    if isinstance(token_usage, dict):
                        in_tok = int(token_usage.get("input_tokens") or token_usage.get("prompt_tokens") or 0)
                        out_tok = int(token_usage.get("output_tokens") or token_usage.get("completion_tokens") or 0)

            total_input_tokens += in_tok
            total_output_tokens += out_tok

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

            normalized = clean_json_string(raw_text)
            try:
                parsed = json.loads(normalized)
                factor = float(parsed.get("factor", 1.0))
                factors.append(factor)
            except Exception as e:
                logger.warning(f"[LLM_BATCH_CONVERTOR] Failed to parse response {q_idx}: {e}; using 1.0")
                factors.append(1.0)

        # Record LLM cost
        if total_input_tokens or total_output_tokens:
            batch_cost = _add_rag_llm_usage(chosen_model, total_input_tokens, total_output_tokens)
            logger.info(
                f"[LLM_BATCH_CONVERTOR COST] model={chosen_model} "
                f"input_tokens={total_input_tokens} output_tokens={total_output_tokens} "
                f"cost_usd={batch_cost:.6f}"
            )

        return factors, batch_cost

    except Exception as e:
        logger.warning(f"[LLM_BATCH_CONVERTOR] Failed to convert batch: {e}; falling back to 1.0 for all")
        return [1.0] * len(ingredient_unit_pairs), 0.0


def unit_convertor(
    text_queries: List[str],
    weights: List[float] = None,
    units: List[str] = None,
    k: int = 1,
    fetch_k: int = 1,
    model_name: str = "gpt-4o-mini",
) -> List[List[Dict[str, Any]]]:
    """
    Batch version of run_query.
    """
    vectordb_state = get_vectordb_state()
    if not text_queries:
        return []
    
    if weights is None:
        weights = [100.0] * len(text_queries)
    
    if len(weights) != len(text_queries):
        # adjust weights to match queries length
        if len(weights) < len(text_queries):
            weights.extend([100.0] * (len(text_queries) - len(weights)))
        else:
            weights = weights[:len(text_queries)]

    k = int(os.getenv("TEXT_DEFAULT_K", 1))
    fetch_k = int(os.getenv("TEXT_DEFAULT_FETCH_K", 1))

    # Batch Embedding
    try:
        text_query_embeddings = vectordb_state["text_embedder"].embed_documents([t.strip() for t in text_queries])
    except Exception as e:
        logger.error(f"Batch embedding failed: {e}")
        return [[] for _ in text_queries]

    all_results_list = []

    # Vector Search + BM25 for each query
    # We loop here because Chroma/LangChain doesn't support batch MMR easily

    # First pass: collect all queries that need LLM conversion
    llm_conversion_requests = []
    query_indices_needing_llm = []

    for i, (query, embedding, weight, unit) in enumerate(zip(text_queries, text_query_embeddings, weights, units)):
        query = query.strip()
        query_results = []
        # if query == "water":
        #     continue

        # MMR Search
        try:
            res_text_vector = _mmr_search_by_vector(
                vectordb_state["portion_db"],
                embedding,
                k,
                fetch_k
            )
            query_results.extend(res_text_vector)
            conversion_factors = json.loads(res_text_vector[0].metadata["conversion_factors"])
            if unit in conversion_factors.keys():
                conversion_factor = conversion_factors[unit]
                weight_in_g = weight * conversion_factor
                result = weight_in_g
                logger.info(f"[BATCH_CONVERT] '{query}'initial weight: {weight}'{unit}' -> {conversion_factor} grams/{unit}, weight_in_g={weight_in_g}")
                query_results.append(result)
                logger.info(f"Vector search found {len(res_text_vector)} relevant chunks for query: '{query}'")
            
            elif unit == "g" or unit == "ml":
                conversion_factor = 1
                weight_in_g = weight * conversion_factor
                result = weight_in_g
                logger.info(f"[BATCH_CONVERT] '{query}'initial weight: {weight}'{unit}' -> {conversion_factor} grams/{unit}, weight_in_g={weight_in_g}")
                query_results.append(result)
                
            else:
                # Collect for batch LLM conversion
                llm_conversion_requests.append({"ingredient": query, "unit": unit})
                query_indices_needing_llm.append(i)
                query_results.append(0.0)  # Placeholder, will be updated after LLM batch
                
        except Exception as e:
            logger.warning(f"Vector search failed for '{query}': {e}")
            query_results.append(0.0)  # Placeholder

        all_results_list.append(query_results)

    # Batch process LLM conversions if any are needed
    batch_cost = 0.0
    if llm_conversion_requests:
        logger.info(f"Batch processing {len(llm_conversion_requests)} LLM conversion requests")
        llm_factors, batch_cost = llm_batch_convertor(model_name, llm_conversion_requests)

        # Update the results with LLM factors
        for req_idx, query_idx in enumerate(query_indices_needing_llm):
            if req_idx < len(llm_factors):
                factor = llm_factors[req_idx]
                weight = weights[query_idx]
                weight_in_g = weight * factor
                # Update the last element (the placeholder result) in the query results
                all_results_list[query_idx][-1] = weight_in_g
                logger.info(f"[BATCH_CONVERT] '{text_queries[query_idx]}'initial weight: {weight}'{units[query_idx]}' -> {factor} grams/{units[query_idx]}, weight_in_g={weight_in_g}")

    logger.info(f"Batch search completed for {len(text_queries)} queries")   
    return all_results_list, batch_cost


def get_conversion_factors_for_query(
    query: str,
    k: Optional[int] = None,
    fetch_k: Optional[int] = None,
) -> List[str]:
    """
    Return the available unit keys (conversion factors are stored internally) for a single ingredient query.

    This uses the same `portion_db` vector search as `unit_convertor` and reads the
    `conversion_factors` JSON stored in the top match's metadata.

    If anything fails (no query, no results, missing metadata, parse errors), returns [].
    """
    q = (query or "").strip()
    if not q:
        return []

    vectordb_state = get_vectordb_state()

    if k is None:
        k = int(os.getenv("TEXT_DEFAULT_K", 1))
    if fetch_k is None:
        fetch_k = int(os.getenv("TEXT_DEFAULT_FETCH_K", 1))

    # Embed single query
    try:
        embedding = vectordb_state["text_embedder"].embed_documents([q])[0]
    except Exception as e:
        logger.warning(f"[GET_CONVERSION_FACTORS] Embedding failed for {q!r}: {e}")
        return []

    # Vector search + metadata parsing
    try:
        res_text_vector = _mmr_search_by_vector(
            vectordb_state["portion_db"],
            embedding,
            int(k),
            int(fetch_k),
        )
        if not res_text_vector:
            return []

        meta = getattr(res_text_vector[0], "metadata", None) or {}
        raw_factors = meta.get("conversion_factors")
        if not raw_factors:
            return []

        parsed = json.loads(raw_factors) if isinstance(raw_factors, str) else raw_factors
        if not isinstance(parsed, dict):
            return []

        # Normalize to Dict[str, float]
        normalized: Dict[str, float] = {}
        for unit, factor in parsed.items():
            try:
                normalized[str(unit)] = float(factor)
            except Exception:
                continue

        return list(normalized.keys())

    except Exception as e:
        logger.warning(f"[GET_CONVERSION_FACTORS] Vector search/parse failed for {q!r}: {e}")
        return []


def get_conversion_factors_for_query_with_match(
    query: str,
    k: Optional[int] = None,
    fetch_k: Optional[int] = None,
) -> tuple[Optional[str], List[str]]:
    """
    Return (matched_food_description, conversion_factor_units) for a single ingredient query.

    - matched_food_description: the `page_content` (food_desc) of the top portion_db match (or None).
    - conversion_factor_units: list of available unit keys from that match's metadata.

    If anything fails, returns (None, []).
    """
    q = (query or "").strip()
    if not q:
        return (None, [])

    vectordb_state = get_vectordb_state()

    if k is None:
        k = int(os.getenv("TEXT_DEFAULT_K", 1))
    if fetch_k is None:
        fetch_k = int(os.getenv("TEXT_DEFAULT_FETCH_K", 1))

    try:
        embedding = vectordb_state["text_embedder"].embed_documents([q])[0]
    except Exception as e:
        logger.warning(f"[GET_CONVERSION_FACTORS_WITH_MATCH] Embedding failed for {q!r}: {e}")
        return (None, [])

    try:
        res_text_vector = _mmr_search_by_vector(
            vectordb_state["portion_db"],
            embedding,
            int(k),
            int(fetch_k),
        )
        if not res_text_vector:
            return (None, [])

        top = res_text_vector[0]
        matched_name = getattr(top, "page_content", None) or None
        meta = getattr(top, "metadata", None) or {}

        raw_factors = meta.get("conversion_factors")
        if not raw_factors:
            return (matched_name, [])

        parsed = json.loads(raw_factors) if isinstance(raw_factors, str) else raw_factors
        if not isinstance(parsed, dict):
            return (matched_name, [])

        normalized: Dict[str, float] = {}
        for unit, factor in parsed.items():
            try:
                normalized[str(unit)] = float(factor)
            except Exception:
                continue

        return (matched_name, list(normalized.keys()))

    except Exception as e:
        logger.warning(
            f"[GET_CONVERSION_FACTORS_WITH_MATCH] Vector search/parse failed for {q!r}: {e}"
        )
        return (None, [])


if __name__ == "__main__":

    # Example of batch usage
    ingredients = [
    "salt", "salt", "salt", "salt", "salt",
    "salt", "salt", "salt", "salt", "salt"
]
    weights = [
    5,      # common
    1,
    1,
    0.5,
    2,
    1,      # unusual
    1,
    1,
    1,
    0.25
]
    units = [
    "g",        # common
    "tsp",
    "tbsp",
    "cup",
    "oz",
    "pinch",    # unusual
    "sachet",
    "grain",
    "handful",
    "gal"
]    
    
    logger.info(f"running batch query for: {ingredients}")
    state = get_vectordb_state()
    batch_results, batch_cost = unit_convertor(ingredients, weights=weights, units=units, k=1, fetch_k=1, model_name="gpt-4o-mini")
    
