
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
from logging_config import get_logger
from app.models.schemas import Ingredient, IngredientExtractionOutput, IngredientNutrientRequest, NutrientField

# ---- Added imports for Monta embedder ----
from typing import Optional
import yaml  # type: ignore
import sys as _sys
from pathlib import Path as _Path
import ast
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field
from utils import llm_utils

logger = get_logger(__name__)


class _CookTypeLLMOutput(BaseModel):
    cook_type: str = Field(
        description=(
            "Normalized cook method label. "
            "One of: raw, boiled, simmered, steamed, poached, blanched, baked, roasted, "
            "grilled, broiled, pan_fried, deep_fried, stir_fried, pressure_cooked, "
            "slow_cooked, sous_vide, air_fried, smoked, braised, pan_boiled, cooked."
        )
    )

# ---------------- RAG cost tracking ----------------

# Pricing in USD per 1M tokens (approximate; update if your account uses different pricing)
_RAG_LLM_PRICING: Dict[str, Dict[str, float]] = {
    # Default RAG LLM in this repo
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    # Common aliases resolved via alias_map further below
    "gpt-4o": {"input": 5.0, "output": 15.0},  # example; adjust if needed
    "gpt-4.1": {"input": 5.0, "output": 15.0},
}

# Embedding model pricing (USD per 1M tokens)
_RAG_EMBED_PRICING: Dict[str, float] = {
    "text-embedding-3-small": 0.02,
}

_RAG_COST_STATE: Dict[str, float] = {
    "embedding_tokens": 0.0,
    "embedding_cost_usd": 0.0,
    "llm_input_tokens": 0.0,
    "llm_output_tokens": 0.0,
    "llm_cost_usd": 0.0,
}


def _reset_rag_cost_state() -> None:
    """Reset RAG cost accumulators."""
    _RAG_COST_STATE["embedding_tokens"] = 0.0
    _RAG_COST_STATE["embedding_cost_usd"] = 0.0
    _RAG_COST_STATE["llm_input_tokens"] = 0.0
    _RAG_COST_STATE["llm_output_tokens"] = 0.0
    _RAG_COST_STATE["llm_cost_usd"] = 0.0


def _estimate_tokens(text: str) -> int:
    """
    Very rough token estimator used only for pricing embeddings.
    Assumes ~4 characters per token.
    """
    if not text:
        return 0
    return max(1, len(text) // 4)


def _add_rag_embedding_usage(model_name: str, tokens: int) -> float:
    """
    Record embedding token usage and return cost for this call.
    """
    if tokens <= 0:
        return 0.0
    price = _RAG_EMBED_PRICING.get(model_name)
    if not price:
        return 0.0
    cost = tokens / 1_000_000.0 * price
    _RAG_COST_STATE["embedding_tokens"] += float(tokens)
    _RAG_COST_STATE["embedding_cost_usd"] += cost
    return cost


def _add_rag_llm_usage(model_name: str, input_tokens: int, output_tokens: int) -> float:
    """
    Record LLM token usage and return cost for this batch.
    """
    if input_tokens < 0:
        input_tokens = 0
    if output_tokens < 0:
        output_tokens = 0
    pricing = _RAG_LLM_PRICING.get(model_name)
    if not pricing:
        return 0.0

    input_cost = input_tokens / 1_000_000.0 * pricing["input"]
    output_cost = output_tokens / 1_000_000.0 * pricing["output"]
    total = input_cost + output_cost

    _RAG_COST_STATE["llm_input_tokens"] += float(input_tokens)
    _RAG_COST_STATE["llm_output_tokens"] += float(output_tokens)
    _RAG_COST_STATE["llm_cost_usd"] += total
    return total


def get_rag_cost_summary(reset: bool = True) -> Dict[str, float]:
    """
    Return a summary of RAG embedding + LLM usage and cost.

    Returns a dict with:
      - embedding_tokens
      - embedding_cost_usd
      - llm_input_tokens
      - llm_output_tokens
      - llm_cost_usd
      - rag_total_cost_usd

    If reset=True (default), the internal counters are cleared after reading.
    """
    summary = {
        "embedding_tokens": float(_RAG_COST_STATE["embedding_tokens"]),
        "embedding_cost_usd": float(_RAG_COST_STATE["embedding_cost_usd"]),
        "llm_input_tokens": float(_RAG_COST_STATE["llm_input_tokens"]),
        "llm_output_tokens": float(_RAG_COST_STATE["llm_output_tokens"]),
        "llm_cost_usd": float(_RAG_COST_STATE["llm_cost_usd"]),
    }
    summary["rag_total_cost_usd"] = summary["embedding_cost_usd"] + summary["llm_cost_usd"]

    if reset:
        _reset_rag_cost_state()

    return summary


# ---------------- Single-ingredient shortcut (dish-name -> dataset match) ----------------

def _cosine_similarity(a: List[float], b: List[float]) -> float:
    """
    Cosine similarity between two vectors.
    Returns 0.0 if one vector is empty/zero-norm.
    """
    try:
        va = np.array(a, dtype=np.float32)
        vb = np.array(b, dtype=np.float32)
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        if denom <= 0:
            return 0.0
        return float(np.dot(va, vb) / denom)
    except Exception:
        return 0.0


def _estimate_embedding_cost_usd(model_name: str, text: str) -> float:
    """
    Estimate embedding cost without mutating the global RAG cost counters.
    """
    try:
        tokens = _estimate_tokens(text or "")
        if tokens <= 0:
            return 0.0
        price = _RAG_EMBED_PRICING.get(model_name)
        if not price:
            return 0.0
        return float(tokens / 1_000_000.0 * price)
    except Exception:
        return 0.0


def _estimate_llm_cost_usd(
    model_name: str,
    *,
    input_text: str,
    output_text: str,
    usage: Optional[Dict[str, Any]] = None,
) -> float:
    """
    Estimate LLM cost without mutating the global RAG cost counters.
    Uses usage tokens if available; falls back to rough estimations.
    """
    try:
        pricing = _RAG_LLM_PRICING.get(model_name)
        if not pricing:
            return 0.0

        in_tok = out_tok = 0
        if isinstance(usage, dict):
            in_tok = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
            out_tok = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)

        if in_tok <= 0:
            in_tok = _estimate_tokens(input_text or "")
        if out_tok <= 0:
            out_tok = _estimate_tokens(output_text or "")

        input_cost = (in_tok / 1_000_000.0) * float(pricing["input"])
        output_cost = (out_tok / 1_000_000.0) * float(pricing["output"])
        return float(input_cost + output_cost)
    except Exception:
        return 0.0


def _llm_choose_best_dataset_candidate(
    *,
    query: str,
    refs: List[Dict[str, Any]],
    model_name: str = "gpt-4o-mini",
) -> Optional[Dict[str, Any]]:
    """
    Use LLM to choose the best candidate from refs for a single query.
    Expects `refs` items like: {"idx": int, "ingredient_name": str, "food_code": Any, "data_type": str}
    Returns the chosen ref dict (same shape) or None.
    """
    if not refs:
        return None

    cfg = load_rag_config()
    system_prompt = (cfg.get("system_prompt") or "").strip()
    if not system_prompt:
        return None

    ref_lines = []
    for r in refs:
        ref_lines.append(
            f"{r['idx']}: {r.get('ingredient_name','')}, food_code: {r.get('food_code','')}, data_type: {r.get('data_type','')}"
        )

    user_prompt = (
        f"Query: {query}\n\n"
        "Retrievals (index, ingredient_name, food_code, data_type):\n"
        + "\n".join(ref_lines)
        + "\n\n"
    )

    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not api_key:
        # Can't call LLM; fallback to first candidate.
        return refs[0]

    llm = ChatOpenAI(
        model=model_name,
        temperature=0.0,
        top_p=1,
        openai_api_key=api_key,
        model_kwargs={"response_format": {"type": "json_object"}},
    )

    try:
        resp = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
        raw_content = getattr(resp, "content", "") or ""
        normalized = clean_json_string(str(raw_content))
        parsed = json.loads(normalized) if normalized else {}

        idx = int(parsed.get("idx", 0))
        if idx < 0 or idx >= len(refs):
            idx = 0

        # Try to align by idx (refs are indexed 0..n-1 in construction)
        chosen = refs[idx]

        # Best-effort validate ingredient_name; if model returned one, prefer it only if it matches ref.
        ing_name = str(parsed.get("ingredient_name") or "").strip()
        if ing_name and ing_name != str(chosen.get("ingredient_name") or ""):
            # keep canonical
            pass

        # Attach usage if present so caller can estimate cost if desired.
        usage_meta = getattr(resp, "usage_metadata", None)
        if not isinstance(usage_meta, dict):
            resp_meta = getattr(resp, "response_metadata", None)
            if isinstance(resp_meta, dict):
                usage_meta = resp_meta.get("token_usage") or resp_meta.get("usage") or None

        chosen = dict(chosen)
        if isinstance(usage_meta, dict):
            chosen["_llm_usage"] = usage_meta
        chosen["_llm_raw_output"] = normalized
        return chosen
    except Exception as e:
        logger.warning(f"LLM candidate selection failed for query={query!r}: {e}")
        return refs[0]


def try_extract_single_ingredient_from_dataset(
    request: IngredientNutrientRequest,
    *,
    similarity_threshold: Optional[float] = None,
) -> Optional[tuple[IngredientExtractionOutput, float]]:
    """
    Attempt a fast-path ingredient extraction:
      - Retrieve the single most similar dataset food for request.dish_name (k=1, fetch_k=1)
      - Compute cosine similarity between embeddings of (dish_name) and (retrieved food)
      - If similarity < threshold: return None
      - Else: return an IngredientExtractionOutput with a single Ingredient whose name is the
        retrieved food description and amount equals the resolved serving size weight.

    Notes:
    - This function avoids mutating the global RAG cost counters; it estimates embedding cost locally.
    - Serving-size resolution follows `main.py:585-594` logic, but without `inv_weight_factor`.
    """
    if not isinstance(request, IngredientNutrientRequest):
        return None
    
    dish_name_original = str(getattr(request, "dish_name", "") or "").strip()
    dish_name = str(getattr(request, "dish_name", "") or "").strip().lower()
    if not dish_name:
        return None

    # Threshold (env override)
    if similarity_threshold is None:
        try:
            similarity_threshold = float(os.getenv("SINGLE_INGREDIENT_SIM_THRESHOLD", "0.7"))
        except Exception:
            similarity_threshold = 0.85

    # Vector retrieval (k=1, fetch_k=1)
    state = get_vectordb_state()
    embedder = state.get("text_embedder")
    vectordb = state.get("text_db")
    if embedder is None or vectordb is None:
        return None

    # Use underlying OpenAIEmbeddings directly to avoid mutating the global RAG cost counters.
    raw_embeddings = getattr(embedder, "embeddings", None)
    embedding_model = str(getattr(embedder, "model_name", "text-embedding-3-small") or "text-embedding-3-small")
    if raw_embeddings is None:
        return None

    try:
        query_vec = raw_embeddings.embed_query(dish_name)
        docs = retry_with_logging(
            "single_ingredient_dataset_search",
            _mmr_search_by_vector,
            vectordb,
            query_vec,
            5,
            5,
        )
        docs = _exclude_market_acquisition(docs)
        if not docs:
            docs = retry_with_logging(
                "single_ingredient_dataset_search",
                _mmr_search_by_vector,
                vectordb,
                query_vec,
                10,
                10,
            )
            docs = _exclude_market_acquisition(docs[5:10])
    except Exception as e:
        logger.warning(f"single-ingredient shortcut search failed for {dish_name!r}: {e}")
        return None

    if not docs:
        return None

    # Build top-5 candidate refs for the LLM chooser
    refs: List[Dict[str, Any]] = []
    for i, d in enumerate(docs[:5]):
        md = getattr(d, "metadata", {}) or {}
        desc = md.get("description").lower() or md.get("_index_col") or getattr(d, "page_content", "") or ""
        desc = str(desc).strip()
        if not desc:
            continue
        refs.append(
            {
                "idx": len(refs),
                "ingredient_name": desc,
                "food_code": md.get("fdc_id") or "",
                "data_type": md.get("data_type") or "",
            }
        )

    if not refs:
        return None

    # Choose best candidate via LLM using system prompt from rag_config.yaml
    chosen_ref = _llm_choose_best_dataset_candidate(query=dish_name, refs=refs, model_name="gpt-4o-mini")
    if not chosen_ref:
        return None

    candidate = str(chosen_ref.get("ingredient_name") or "").strip().lower()
    if not candidate:
        return None

    # Cosine similarity between dish_name embedding and candidate embedding
    try:
        cand_vec = raw_embeddings.embed_query(candidate)
        sim = _cosine_similarity(query_vec, cand_vec)
    except Exception as e:
        logger.warning(f"single-ingredient shortcut similarity failed for {dish_name!r}: {e}")
        return None

    if sim < float(similarity_threshold or 0.0) and dish_name.lower() not in candidate.lower():
        logger.info(
            f"[SINGLE_ING] miss dish={dish_name_original!r} candidate={candidate!r} "
            f"sim={sim:.4f} threshold={similarity_threshold}"
        )
        return None

    # Estimate embedding costs (two embedding calls: dish_name + candidate)
    embedding_cost_usd = _estimate_embedding_cost_usd(embedding_model, dish_name) + _estimate_embedding_cost_usd(
        embedding_model, candidate
    )
    # Include LLM selection cost (best-effort estimate) without mutating global cost counters.
    llm_usage = chosen_ref.get("_llm_usage") if isinstance(chosen_ref, dict) else None
    llm_raw = str(chosen_ref.get("_llm_raw_output") or "") if isinstance(chosen_ref, dict) else ""
    llm_cost_usd = _estimate_llm_cost_usd(
        "gpt-4o-mini",
        input_text=dish_name + "\n" + "\n".join(r.get("ingredient_name", "") for r in refs),
        output_text=llm_raw,
        usage=llm_usage if isinstance(llm_usage, dict) else None,
    )

    ingred_cost_usd = float(embedding_cost_usd + (llm_cost_usd or 0.0))

    out = IngredientExtractionOutput(
        dish_name=dish_name,
        description=getattr(request, "description", None),
        cuisine_type=getattr(request, "cuisine_type", None),
        ingredients=[
            Ingredient(
                name=candidate,
                amount=float(0),
                unit="g",  # UnitEnum accepts "g" or "ml"
                cook_method=None,
                sub_ingredients=None,
            )
        ],
    )
    fdc_id = docs[chosen_ref["idx"]].metadata["fdc_id"]

    logger.info(
        f"[SINGLE_ING] HIT dish={dish_name_original!r} candidate={candidate!r} fdc_id={fdc_id!r} sim={sim:.4f} "
        f"cost_usd~={ingred_cost_usd:.6f}"
    )
    if docs[chosen_ref["idx"]].metadata["data_type"] == "branded_food":
        from app.agents.custom_ingred_find import extract_branded_food_ingredients
        from app.agents.custom_nutrient_calc import calculate_branded_food_nutrients

        md = docs[chosen_ref["idx"]].metadata
        
        # Parse ingredients
        try:
            ss_val = float(md.get("serving_size", 100))
        except (ValueError, TypeError):
            ss_val = 100.0
        ss_unit = str(md.get("serving_size_unit", "g"))
        if ss_unit not in ['g', 'ml']:
            if ss_unit == 'MLT':
                ss_unit="ml"
            else:
                ss_unit='g'
        # if md["branded_food_category"] == "soda":
        ing_out, ing_cost = extract_branded_food_ingredients(
            dish_name=dish_name,
            ingredients_text=str(md.get("ingredients", "")),
            serving_size_value=ss_val,
            serving_size_unit=ss_unit,
            model_name="gpt-4o-mini"
        )
        
        # Parse nutrients
        nut_out, burn_rate = calculate_branded_food_nutrients(
            dish_name=dish_name,
            nutrients_str=str(md.get("nutrients", ""))
        )

        # If ingredients contain caffeine and nutrients are lower, add ingredient caffeine amount.
        try:
            caffeine_ingredients = []
            for ing in getattr(ing_out, "ingredients", []) or []:
                if "caffein" in str(getattr(ing, "name", "")).lower():
                    caffeine_ingredients.append(ing)
                for sub in getattr(ing, "sub_ingredients", []) or []:
                    if "caffein" in str(getattr(sub, "name", "")).lower():
                        caffeine_ingredients.append(sub)

            nutrients_list = getattr(nut_out, "nutrients", []) or []
            has_caffeine_nutrient = any(
                "caffeine" in str(getattr(nf, "nutrientName", "")).lower()
                for nf in nutrients_list
            )

            if not has_caffeine_nutrient and len(caffeine_ingredients) > 0:
                units = [
                    (getattr(getattr(c_ing, "unit", None), "value", None) or str(getattr(c_ing, "unit", ""))).strip()
                    for c_ing in caffeine_ingredients
                    if (getattr(getattr(c_ing, "unit", None), "value", None) or str(getattr(c_ing, "unit", ""))).strip()
                ]
                if units and all(u == units[0] for u in units):
                    ing_sum = 0.0
                    for c_ing in caffeine_ingredients:
                        try:
                            ing_sum += float(getattr(c_ing, "amount", 0.0) or 0.0) * (100/ss_val)
                        except (TypeError, ValueError):
                            continue
                    if ing_sum > 0:
                        nutrients_list.append(
                            NutrientField(
                                nutrientName="Caffeine",
                                value=ing_sum,
                                unit=units[0],
                                source="USDA",
                            )
                        )
            else:
                for nf in nutrients_list:
                    if "caffeine" not in str(getattr(nf, "nutrientName", "")).lower():
                        continue
                    nf_unit = str(getattr(nf, "unit", "")).strip()
                    if not nf_unit:
                        continue
                    ing_sum = 0.0
                    for c_ing in caffeine_ingredients:
                        ing_unit = str(getattr(c_ing, "unit", "")).strip()
                        if ing_unit != nf_unit:
                            continue
                        try:
                            ing_sum += float(getattr(c_ing, "amount", 0.0) or 0.0) * (100/ss_val)
                        except (TypeError, ValueError):
                            continue
                    if ing_sum > 0:
                        try:
                            nf_value = float(getattr(nf, "value", 0.0) or 0.0)
                        except (TypeError, ValueError):
                            nf_value = 0.0
                        if nf_value == 0.0:
                            nf.value = nf_value + ing_sum
        except Exception:
            pass
        
        total_cost = ingred_cost_usd + ing_cost
        serving_size = ss_val
        serving_size_unit = ss_unit

        # Return structured objects: (Ingredients, Cost, (Nutrients, BurningRate))
        return ing_out, total_cost, (nut_out, burn_rate), serving_size, serving_size_unit
    else:
        return out, ingred_cost_usd, None, None, None


# Special fixes where normalized main-name differs from retention key
SPECIAL_ALIASES = {
    "vitamin_a_rae": "vitamin_a_re",  # USDA name vs your retention key
    "vitamin_b_6": "vitamin_b6",      # dash vs no dash
}

def normalize_nutrient_name(name: str) -> str:
    """
    Normalize nutrient names from 'main' so they line up with
    retention_value.keys() like 'calcium_ca', 'vitamin_c_total_ascorbic_acid', etc.
    """
    s = name.lower()
    # Replace non-alphanumerics with underscore
    s = re.sub(r'[^a-z0-9]+', '_', s)
    # Collapse multiple underscores and trim
    s = re.sub(r'_+', '_', s).strip('_')
    # Apply manual aliases (RAE vs RE, B-6 vs B6, etc.)
    s = SPECIAL_ALIASES.get(s, s)
    return s

def parse_dicts_string(raw: str) -> list[dict]:
    """
    Convert a string of comma-separated Python dict literals into a list of dicts.
    Works whether the input is already a list literal or just dicts separated by commas.
    """
    s = raw.strip()
    if not s:
        return []
    if not s.startswith('['):
        s = f'[{s}]'  # make it a list literal
    return ast.literal_eval(s)

# Load environment variables from .env file
def load_environment():
    """Load environment variables with robust path resolution."""
    script_dir = Path(__file__).parent

    # Possible .env file locations (in order of preference)
    possible_env_paths = [
        script_dir.parent / ".env",  # Parent directory (main project)
        script_dir / ".env",         # Same directory as script
        Path.cwd() / ".env",         # Current working directory
    ]

    env_loaded = False
    try:
        from dotenv import load_dotenv as _load
    except Exception:
        _load = None

    for env_path in possible_env_paths:
        if env_path.exists() and _load is not None:
            try:
                result = _load(env_path, override=True)
                if result:
                    logger.info(f"Loaded .env from: {env_path}")
                    env_loaded = True
                    break
                else:
                    logger.warning(f".env file found at {env_path} but no variables loaded")
            except Exception as e:
                logger.warning(f"Error loading .env from {env_path}: {e}")
        else:
            logger.debug(f".env not found at: {env_path}")

    if not env_loaded:
        logger.warning("No .env file found. Please ensure .env exists with required variables")
        logger.info("Expected .env locations:")
        for path in possible_env_paths:
            logger.info(f"   - {path}")

    return env_loaded

# Initialize environment loading
load_environment()


def clean_json_string(json_string):
    json_string = json_string.strip('`')
    json_string = re.sub(r'<[^>]+>', '', json_string)
    json_string = json_string.replace('\xa0', ' ')
    json_string = re.sub(r'\s+', ' ', json_string).strip()
    # Remove "json " prefix if it exists
    if json_string.lower().startswith('json '):
        json_string = json_string[5:].lstrip()
    return json_string

# ---------------- Config Loader ----------------
def load_rag_config() -> Dict[str, Any]:
    """
    Load YAML config for RAG. Search order:
      1) RAG_CONFIG_PATH env var (file path)
      2) ./RAG/rag_config.yaml
      3) ./rag_config.yaml
    Returns {} if none found or invalid.
    """
    candidates: List[Path] = []
    env_path = Path(__file__).parent / "RAG" / "rag_config.yaml"
    
    if env_path:
        candidates.append(Path(env_path))
    script_dir = Path(__file__).parent
    candidates.append(script_dir / "rag_config.yaml")
    candidates.append(Path.cwd() / "rag_config.yaml")

    for p in candidates:
        try:
            if p.exists():
                with p.open("r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
                    if isinstance(data, dict):
                        logger.info(f"Loaded RAG config from: {p}")
                        return data
        except Exception as e:
            logger.warning(f"Failed to load config from {p}: {e}")
    logger.warning("No RAG config file found; using defaults and environment fallbacks.")
    return {}

# ---------------- Embedding Interfaces ----------------

class OpenAITextEmbeddings:
    """LangChain-style embeddings for text using OpenAI's text-embedding-ada-002."""
    def __init__(self, model_name: str = "text-embedding-3-small", api_key: Optional[str] = None):
        resolved_key = self._resolve_api_key(explicit_key=api_key)
        # Mask the API key for security
        masked_key = resolved_key[:8] + "..." + resolved_key[-4:] if len(resolved_key) > 12 else resolved_key
        logger.info(f"[OK] OpenAI client initialized with key: {masked_key}")
        self.model_name = model_name
        self.embeddings = OpenAIEmbeddings(
            model=model_name,
            openai_api_key=resolved_key
        )

    @staticmethod
    def _resolve_api_key(explicit_key: Optional[str] = None) -> str:
        """Resolve OpenAI API key from explicit arg, env vars, or a misformatted .env line.

        Handles cases where .env accidentally splits the key across multiple lines.
        """
        if explicit_key and explicit_key.strip():
            return explicit_key.strip().strip('"').strip("'")

        env_key = os.getenv("OPENAI_API_KEY")
        if env_key and env_key.strip():
            return env_key.strip().strip('"').strip("'")

        # Fallback: try to recover key from a broken .env by concatenating following lines
        try:
            candidate_paths = [
                Path.cwd() / ".env",
                Path(__file__).parent / ".env",
                Path(__file__).parent.parent / ".env",
            ]
            for p in candidate_paths:
                if p.exists():
                    with p.open("r", encoding="utf-8") as f:
                        lines = [ln.rstrip("\n") for ln in f]
                    for i, ln in enumerate(lines):
                        if ln.startswith("OPENAI_API_KEY="):
                            value = ln.split("=", 1)[1].strip()
                            # concatenate subsequent lines that don't contain another KEY=
                            j = i + 1
                            while j < len(lines) and ("=" not in lines[j] or lines[j].startswith("#") or not lines[j].strip()):
                                if lines[j].strip() and not lines[j].lstrip().startswith("#"):
                                    value += lines[j].strip()
                                j += 1
                            value = value.strip().strip('"').strip("'")
                            if value:
                                return value
        except Exception:
            pass

        raise ValueError("OPENAI_API_KEY environment variable is not set. Set it in .env (single line) or pass --openai-api-key.")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        # Estimate token usage for embeddings and track cost
        total_tokens = sum(_estimate_tokens(t) for t in texts)
        cost = _add_rag_embedding_usage(self.model_name, total_tokens)
        if total_tokens > 0:
            logger.info(
                f"[RAG COST] Embeddings model={self.model_name} "
                f"tokens={total_tokens} cost_usd={cost:.6f}"
            )
        return self.embeddings.embed_documents(texts)

    def embed_query(self, text: str) -> List[float]:
        tokens = _estimate_tokens(text)
        cost = _add_rag_embedding_usage(self.model_name, tokens)
        if tokens > 0:
            logger.info(
                f"[RAG COST] Embedding query model={self.model_name} "
                f"tokens={tokens} cost_usd={cost:.6f}"
            )
        return self.embeddings.embed_query(text)

def find_similar_text_by_vector_via_state(state_db: Chroma, text_query_embedding: List[float], k: int, fetch_k: np.int_):
    return _mmr_search_by_vector(state_db, text_query_embedding, k, fetch_k)

def find_similar_text_via_bm25(state_db: Chroma, text_query: str, k: int = 2):
    """
    Use BM25 algorithm to find exact word matches in text chunks.
    BM25 is excellent for keyword-based search and exact word matching.
    """
    try:
        # Get all documents from the vector store
        docs = state_db.get()['documents']
        metadatas = state_db.get()['metadatas']

        if not docs:
            logger.warning("No documents found in the database for BM25 search")
            return []

        # Create BM25 retriever from documents
        bm25_retriever = BM25Retriever.from_texts(
            texts=docs,
            metadatas=metadatas
        )

        bm25_retriever.k = k  # <-- important: set retriever's internal k

        # Search for the query
        t = text_query
        # Try to handle the split logic safely if it was intended for "Name, Detail" format
        # but fallback to full query if no comma or split fails
        if ',' in text_query:
            parts = text_query.split(',')
            if len(parts) > 1:
                # Logic from original code: take the part after the first comma
                # This might be intended for "Food Code, Description" or similar?
                # Or "Broad Category, Specific Item"?
                # However, if the query is just "apple", we want "apple".
                # If query is "chicken, grilled", parts[1] is "grilled". 
                # Searching just "grilled" is probably not what we want as primary BM25?
                # But the original code did exactly that. 
                # Let's keep original behavior IF it works, else fallback.
                t = parts[1].strip()
        
        # If t became empty or was just whitespace, revert to full query
        if not t:
            t = text_query.strip()

        bm25_docs = bm25_retriever.invoke(t)
        # Convert to the same format as vector search results
        results = []
        for doc in bm25_docs:
            # Create a similarity score (BM25 doesn't provide scores in the same way)
            # We'll use a default score since BM25 ranks by relevance
            # Create a document object similar to vector search results
            # dummy_doc = type("BM25Doc", (), {
            #     "metadata": doc.metadata,
            #     "page_content": doc.page_content
            # })
            results.append(doc)

        logger.info(f"BM25 search found {len(results)} relevant chunks for query: '{text_query}'")
        return results

    except Exception as e:
        logger.error(f"BM25 search failed: {type(e).__name__}: {str(e)}")
        return []


def _mmr_search_by_vector(
    vectordb: Chroma,
    embedding: List[float],
    k: int,
    fetch_k: int,
):
    """MMR search using a precomputed embedding vector for efficiency."""
    docs = vectordb.max_marginal_relevance_search_by_vector(embedding, k=k, fetch_k=fetch_k)
    return list(docs)


def _exclude_market_acquisition(docs: List[Any]) -> List[Any]:
    filtered = []
    for doc in docs or []:
        try:
            data_type = doc.metadata.get("data_type")
        except Exception:
            data_type = None
        if data_type != "market_acquistion":
            filtered.append(doc)
    return filtered


 # Helper function for retry logic with comprehensive error logging
def retry_with_logging(func_name, func, *args, **kwargs):
    max_retries = 3
    last_error = None
    last_error_context = {}

    for attempt in range(1, max_retries + 1):
        try:
            logger.debug(f"{func_name} - Attempt {attempt}/{max_retries}")
            if args:
                logger.debug(f"   Args: {[str(arg)[:100] + '...' if len(str(arg)) > 100 else str(arg) for arg in args]}")
            if kwargs:
                logger.debug(f"   Kwargs: {kwargs}")

            result = func(*args, **kwargs)
            logger.debug(f"{func_name} - Attempt {attempt} succeeded")
            return result

        except Exception as e:
            error_type = type(e).__name__
            error_context = {
                "error_type": error_type,
                "error_message": str(e),
                "attempt": attempt,
                "function": func_name,
                "args_count": len(args),
                "kwargs_keys": list(kwargs.keys()) if kwargs else [],
                "traceback": __import__('traceback').format_exc()
            }
            last_error_context = error_context
            last_error = e

            logger.error(f"{func_name} - ATTEMPT {attempt} FAILED")
            logger.error(f"   Error Type: {error_context['error_type']}")
            logger.error(f"   Error Message: {error_context['error_message']}")
            logger.error(f"   Function: {error_context['function']}")
            logger.error(f"   Args Count: {error_context['args_count']}")
            logger.error(f"   Kwargs Keys: {error_context['kwargs_keys']}")
            logger.error("   Full Traceback:")
            traceback_lines = error_context['traceback'].split('\n')
            for line in traceback_lines:
                logger.error(f"     {line}")

            if attempt == max_retries:
                logger.error(f"{func_name} - MAX RETRIES EXCEEDED after {max_retries} attempts")
                logger.error("   Final Error Summary:")
                logger.error(f"     Type: {error_type}")
                logger.error(f"     Message: {str(e)}")
                logger.error(f"     Function: {func_name}")
                raise e  # Re-raise the last error
            else:
                logger.info(f"{func_name} - RETRYING: Attempt {attempt + 1} in 2 seconds...")
                import time
                time.sleep(2)
                continue

    # This should never be reached
    raise last_error

def parse_dicts_string(raw: str) -> List[Dict[str, Any]]:
    """
    Convert a string representing a Python/JSON-like list of dicts into a list of dicts.
    Accepts either:
      - a JSON array string like: '[{\"nutrient_name\": \"...\", \"value\": 0.1, \"unit\": \"g\"}]'
      - a comma-separated dicts string like: '{\"a\":1},{\"a\":2}'
    Returns [] if parsing fails.
    """
    s = (raw or "").strip()
    if not s:
        return []
    # Try strict JSON first
    try:
        if s[0] == "[" and s[-1] == "]":
            arr = json.loads(s)
            return [it for it in arr if isinstance(it, dict)]
    except Exception:
        pass
    # Fallback: wrap in [] and try python literal eval safely
    try:
        import ast

        if not s.startswith("["):
            s = f"[{s}]"
        val = ast.literal_eval(s)
        if isinstance(val, list):
            return [it for it in val if isinstance(it, dict)]
    except Exception:
        pass
    return []

def _safe_float_from_str(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        if isinstance(value, (int, float)):
            return float(value)
        s = str(value).strip()
        if not s or s.lower() in {"n/a", "na", "nan"}:
            return None
        # remove any non-numeric markers except . and -
        import re as _re
        cleaned = _re.sub(r"[^0-9.\-]+", "", s)
        if cleaned in {"", "-", ".", "-.", ".-"}:
            return None
        return float(cleaned)
    except Exception:
        return None

def _extract_yield_scalar(metadata: Dict[str, Any]) -> Optional[float]:
    # Try common keys
    preferred_keys = [
        " Cooking Yield %",
        "Cooking Yield %",
    ]
    for k in preferred_keys:
        if k in metadata:
            parsed = _safe_float_from_str(metadata.get(k))
            if parsed is not None:
                return max(0.0, parsed) / 100.0
    # Fallback: any key mentioning 'yield' and '%'
    for k, v in metadata.items():
        lk = str(k).lower()
        if "yield" in lk and "%" in lk:
            parsed = _safe_float_from_str(v)
            if parsed is not None:
                return max(0.0, parsed) / 100.0
    return None

def _extract_retention_map(metadata: Dict[str, Any]) -> Dict[str, float]:
    non_nutrient_hints = {
        "code", "group", "description", "preparation", "method", "yield",
        "release", "minimum", "maximum", "moisture", "fat", "_index_col", "_source_line"
    }
    retention: Dict[str, float] = {}
    for key, value in metadata.items():
        key_str = str(key)
        lk = key_str.lower().strip()
        if any(h in lk for h in non_nutrient_hints):
            continue
        parsed = _safe_float_from_str(value)
        if parsed is None:
            continue
        # Treat values > 1 as percentage
        if parsed > 1.0:
            parsed = parsed / 100.0
        # Clamp to [0, 1.5] to avoid extreme values
        parsed = max(0.0, min(parsed, 1.5))
        retention[key_str] = parsed
    return retention

def retention_yield_calculation(
    vectordb_state: Dict[str, Any],
    text_query: str,
    food_desc: str,
    cook_type_retrieved: str,
    cook_type_reference: str,
) -> tuple[Dict[str, float], float]:
    """
    Build a query as 'text_query + cook_type_reference', search in yield and retention DBs.
    Return (retention_map, yield_scalar). Defaults are {} and 1.0 when not found.
    """
    try:
        embedder = vectordb_state["text_embedder"]
        yield_db: Optional[Chroma] = vectordb_state.get("yield_db")
        retention_db: Optional[Chroma] = vectordb_state.get("retention_db")
    except Exception:
        return {}, 1.0

    query = f"{(text_query or '').strip()}, {(cook_type_reference or '').strip()}".strip()
    if not query:
        return {}, 1.0

    try:
        embedding = embedder.embed_query(query)
    except Exception as e:
        logger.error(f"embed_query failed in retention_yield_calculation: {e}")
        return {}, 1.0

    k = int(os.getenv("RY_DEFAULT_K", 1))
    fetch_k = int(os.getenv("RY_DEFAULT_FETCH_K", 3))

    # Search yield
    yield_scalar: float = 1.0
    if yield_db is not None:
        try:
            yield_docs = _mmr_search_by_vector(yield_db, embedding, k=k, fetch_k=fetch_k)
            if yield_docs:
                yd = yield_docs[0]
                ymeta = getattr(yd, "metadata", {}) or {}
                parsed = _extract_yield_scalar(ymeta)
                if parsed is not None and parsed > 0:
                    yield_scalar = float(parsed)
        except Exception as e:
            logger.warning(f"yield search failed: {e}")

    # Search retention
    retention_map: Dict[str, float] = {}
    if retention_db is not None:
        try:
            retention_docs = _mmr_search_by_vector(retention_db, embedding, k=k, fetch_k=fetch_k)
            if retention_docs:
                rd = retention_docs[0]
                rmeta = getattr(rd, "metadata", {}) or {}
                retention_map = _extract_retention_map(rmeta)
        except Exception as e:
            logger.warning(f"retention search failed: {e}")

    return retention_map, yield_scalar


def retention_yield_calculation_batch(
    vectordb_state: Dict[str, Any],
    items_needing_calc: List[Dict[str, Any]]
) -> Dict[int, tuple[Dict[str, float], float]]:
    """
    Batch version of retention_yield_calculation.
    Input: items_needing_calc is a list of dicts with:
        {
            "index": int, # original query index
            "text_query": str,
            "food_desc": str,
            "cook_type_retrieved": str,
            "cook_type_reference": str
        }
    Returns: Dict mapping index -> (retention_map, yield_scalar)
    """
    if not items_needing_calc:
        return {}

    try:
        embedder = vectordb_state["text_embedder"]
        yield_db: Optional[Chroma] = vectordb_state.get("yield_db")
        retention_db: Optional[Chroma] = vectordb_state.get("retention_db")
    except Exception:
        return {item["index"]: ({}, 1.0) for item in items_needing_calc}

    # Prepare queries
    queries = []
    indices = []
    for item in items_needing_calc:
        q = f"{(item['text_query'] or '').strip()}".strip()
        queries.append(q if q else " ")
        indices.append(item["index"])

    if not queries:
        return {item["index"]: ({}, 1.0) for item in items_needing_calc}

    try:
        embeddings = embedder.embed_documents(queries)
    except Exception as e:
        logger.error(f"embed_documents failed in retention_yield_calculation_batch: {e}")
        return {idx: ({}, 1.0) for idx in indices}

    k = int(os.getenv("RY_DEFAULT_K", 1))
    fetch_k = int(os.getenv("RY_DEFAULT_FETCH_K", 3))

    results = {}

    # We have to loop for search because Chroma/LangChain doesn't support batch search with different vectors easily
    # without using internal private methods or looping. Looping is fine for vector search latency usually.
    # Optimization: We could look into batch_search if available in this version of Chroma/LangChain,
    # but standard interface is usually single.
    
    for i, embedding in enumerate(embeddings):
        idx = indices[i]
        yield_scalar: float = 1.0
        retention_map: Dict[str, float] = {}

        # Search yield
        if yield_db is not None:
            try:
                yield_docs = _mmr_search_by_vector(yield_db, embedding, k=k, fetch_k=fetch_k)
                if yield_docs:
                    yd = yield_docs[0]
                    ymeta = getattr(yd, "metadata", {}) or {}
                    parsed = _extract_yield_scalar(ymeta)
                    if parsed is not None and parsed > 0:
                        yield_scalar = float(parsed)
            except Exception as e:
                logger.warning(f"yield search failed for item {idx}: {e}")

        # Search retention
        if retention_db is not None:
            try:
                retention_docs = _mmr_search_by_vector(retention_db, embedding, k=k, fetch_k=fetch_k)
                if retention_docs:
                    rd = retention_docs[0]
                    rmeta = getattr(rd, "metadata", {}) or {}
                    retention_map = _extract_retention_map(rmeta)
            except Exception as e:
                logger.warning(f"retention search failed for item {idx}: {e}")
        
        results[idx] = (retention_map, yield_scalar)

    return results


def generate_llm_answer_with_references_batch(
    vectordb_state, 
    text_queries: List[str], 
    all_results_list: List[List[Any]], 
    weights: List[float]
) -> List[List[Dict[str, Any]]]:
    """
    Batch version of generate_llm_answer_with_references.
    Process multiple queries in one LLM call.
    """
    if not text_queries:
        return []

    # Prepare references structure
    batch_refs = [] # List of refs for each query
    for q_idx, results in enumerate(all_results_list):
        refs = []
        for i, d in enumerate(results):
            md = getattr(d, "metadata", {}) or {}
            desc = md.get("description") or md.get("_index_col") or ""
            type_ = md.get("data_type") or ""
            food_code = md.get("fdc_id") or ""
            if not isinstance(desc, str):
                desc = str(desc)
            refs.append({
                "idx": i, 
                "food_code": food_code, 
                "ingredient_name": desc, 
                "data_type": type_,
                "full_doc": d # Keep reference to doc for nutrient extraction
            })
        batch_refs.append(refs)

    # Fallback logic if API key missing
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    
    selections = {} # Map q_idx -> (selection_idx, food_desc, cook_type)

    if not api_key:
        # Fallback: pick first for all
        for q_idx, refs in enumerate(batch_refs):
            if refs:
                chosen = refs[0]
                cook_type = _heuristic_cook_type(chosen["ingredient_name"])
                selections[q_idx] = (chosen["idx"], chosen["ingredient_name"], cook_type)
            else:
                selections[q_idx] = (0, "", "raw")
    else:
        # Build Batch Prompt
        cfg = load_rag_config()
        # We use the base system prompt directly as we are processing individual queries in batch
        base_system_prompt = (cfg.get("system_prompt") or "").strip()
        batch_system_prompt = base_system_prompt

        # Build Message Batches
        message_batches = []
        
        for q_idx, (query, refs) in enumerate(zip(text_queries, batch_refs)):
            ref_lines = []
            for r in refs:
                ref_lines.append(f"{r['idx']}: {r['ingredient_name']}, food_code: {r['food_code']}, data_type: {r['data_type']}")
            
            user_prompt = (
                f"Query: {query}\n\n"
                "Retrievals (index, ingredient_name, food_code, data_type):\n"
                + "\n".join(ref_lines)
                + "\n\n"
            )
            
            message_batches.append([
                SystemMessage(content=batch_system_prompt),
                HumanMessage(content=user_prompt),
            ])

        # Setup LLM
        model_name = (cfg.get("rag_llm_model") or "gpt-4o-mini")
        chosen_model = model_name or "gpt-4o-mini"
        # Alias mapping (same as original)
        alias_map = {
            "gpt40": "gpt-4o", "gpt-40": "gpt-4o", "gpt4o": "gpt-4o",
            "gpt4o-mini": "gpt-4o-mini", "gpt-4o-mini": "gpt-4o-mini",
            "gpt5-low": "gpt-5", "gpt5-medium": "gpt-5", "gpt5-high": "gpt-5",
            "gpt5-nano": "gpt-5-nano", "gpt-5-nano": "gpt-5-nano",
        }
        chosen_model = alias_map.get(chosen_model, chosen_model)
        
        _llm_kwargs = {
            "model": chosen_model,
            "temperature": 0.1,
            "top_p": 1,
            "openai_api_key": api_key,
            "model_kwargs": {"response_format": {"type": "json_object"}},
        }
        if chosen_model == "gpt-5":
            _llm_kwargs["reasoning"] = {"effort": "low"}
        
        llm = ChatOpenAI(**_llm_kwargs)

        try:
            # llm.batch sends them in one go (or manages concurrency)
            responses = llm.batch(message_batches)

            # Track total token usage for this batch
            total_input_tokens = 0
            total_output_tokens = 0

            for q_idx, resp in enumerate(responses):
                # Extract token usage metadata if available
                d = json.loads(resp.content)
                d_data_type = d.get("data_type", "")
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
                normalized = clean_json_string(str(raw_content))
                try:
                    json_response = json.loads(normalized)
                except Exception:
                    json_response = {}
                
                # Single object expected now
                idx = int(json_response.get("idx", 0))
                food_desc = json_response.get("ingredient_name", "")
                
                # Validate
                if 0 <= q_idx < len(batch_refs):
                    current_refs = batch_refs[q_idx]
                    if not (0 <= idx < len(current_refs)):
                        idx = 0
                        if current_refs:
                            food_desc = current_refs[0]["ingredient_name"]
                    if not food_desc and current_refs:
                        food_desc = current_refs[idx]["ingredient_name"]
                    
                    cook_type = _heuristic_cook_type(food_desc)
                    selections[q_idx] = (idx, food_desc, cook_type)

            # After processing all responses, record LLM cost for this batch
            if total_input_tokens or total_output_tokens:
                batch_cost = _add_rag_llm_usage(chosen_model, total_input_tokens, total_output_tokens)
                logger.info(
                    f"[RAG COST] LLM model={chosen_model} "
                    f"input_tokens={total_input_tokens} output_tokens={total_output_tokens} "
                    f"cost_usd={batch_cost:.6f}"
                )

        except Exception as e:
            logger.error(f"generate_llm_answer_with_references_batch failed: {e}")
            # Fallback will be handled below for missing keys in selections

    # Fill missing selections with fallback
    for q_idx in range(len(text_queries)):
        if q_idx not in selections:
            refs = batch_refs[q_idx]
            if refs:
                chosen = refs[0]
                cook_type = _heuristic_cook_type(chosen["ingredient_name"])
                selections[q_idx] = (chosen["idx"], chosen["ingredient_name"], cook_type)
            else:
                selections[q_idx] = (0, "", "raw")

    # Prepare retention/yield calculation items
    items_needing_calc = []
    for q_idx, (query, (idx, food_desc, cook_type_retrieved)) in enumerate(zip(text_queries, [selections[i] for i in range(len(text_queries))])):
        cook_type_reference = _heuristic_cook_type(query)
        
        if cook_type_retrieved != cook_type_reference and cook_type_retrieved == "raw":
            items_needing_calc.append({
                "index": q_idx,
                "text_query": query,
                "food_desc": food_desc,
                "cook_type_retrieved": cook_type_retrieved,
                "cook_type_reference": cook_type_reference
            })

    # Batch Calculate Retention/Yield
    ry_results = retention_yield_calculation_batch(vectordb_state, items_needing_calc)

    # Finalize Results
    final_output = []
    for q_idx, (query, (idx, food_desc, cook_type_retrieved)) in enumerate(zip(text_queries, [selections[i] for i in range(len(text_queries))])):
        cook_type_reference = _heuristic_cook_type(query)
        weight = weights[q_idx]
        
        # Check if we have valid refs
        if not batch_refs[q_idx]:
            final_output.append([])
            continue

        # Get base nutrients
        # We stored full_doc in batch_refs
        # But wait, selection idx is index into batch_refs[q_idx]
        selected_ref = batch_refs[q_idx][idx]
        food_code = selected_ref["food_code"]
        d_data_type = selected_ref["data_type"]
        doc = selected_ref["full_doc"]
        results = parse_dicts_string(doc.metadata['nutrients'])
        
        # Get retention/yield factors
        if q_idx in ry_results:
            retention_value, yield_value = ry_results[q_idx]
        else:
            retention_value, yield_value = {}, 1.0

        if not retention_value:
             retention_value = {} # ensure dict
        
        text = f"********* Query: {query} ----> Retrieved_food: {food_desc} --> whose code is {food_code} and Data type is: {d_data_type} ------>  cook type for reference food is {cook_type_reference} ---------> cook type for retrieved food is: {cook_type_retrieved} ---------> yield is: {yield_value} ------> retention is: {retention_value} -------> nutrient per 100gr for retrieved food is: {results} \n\n"
        logger.info(text)
        # cache the results in redis
        redis_client = vectordb_state["redis_client"]
        cached_results = {"full_doc":json.dumps(doc.metadata), "retention_value": json.dumps(retention_value), "yield_value": str(yield_value), "cook_type_retrieved": cook_type_retrieved, "cook_type_reference": cook_type_reference}
         # Store query state in Redis hash
        redis_client.hmset(query, cached_results)

        # Apply factors
        final_results_for_query = []
        retention_keys = set(retention_value.keys())
        
        for result in results:
            normalized_name = normalize_nutrient_name(result["nutrient_name"])
            if normalized_name in retention_keys:
                factor = retention_value[normalized_name]
                result["value"] = result["value"] * factor * yield_value * weight / 100.0
            else:
                result["value"] = result["value"] * yield_value * weight / 100.0

            final_results_for_query.append(result)
        
        final_output.append(final_results_for_query)

    return final_output


def generate_llm_answer_with_references(vectordb_state, text_query: str, all_results: List[Any], weight: float = 100):
    """
    Ask an LLM to pick the best matching retrieval and infer a plausible cook_type.

    Input:
      - text_query: user query string (ingredient or food description)
      - all_results: list of LangChain Document objects (from Chroma search)

    Output:
      - (idx, food_desc, cook_type) where:
           idx: integer index of the chosen retrieval (0-based, as shown to the model)
           foof_code: chosen retrieval's food code
           food_desc: chosen retrieval's description text
           cook_type: one of the allowed cook methods
           same: boolean indicating if the chosen retrieval needs retention&yield calculation or not
    """
    # Build compact references: index + description only
    refs = []
    for i, d in enumerate(all_results):
        md = getattr(d, "metadata", {}) or {}
        desc = md.get("description") or md.get("_index_col") or ""
        type = md.get("data_type") or ""
        food_code = md.get("fdc_id") or ""
        if not isinstance(desc, str):
            desc = str(desc)
        refs.append({"idx": i, "food_code": food_code, "ingredient_name": desc, "data_type": type})

    # If nothing to choose from, fallback immediately
    if not refs:
        return 0, "", "raw"

    # System prompt from config (preferred), then env, then a safe default
    cfg = load_rag_config()
    system_prompt = (cfg.get("system_prompt") or "").strip()
        
    

    # User message with query and references
    # Keep it concise to avoid hitting token limits
    ref_lines = []
    
    for r in refs:
        ref_lines.append(f"{r['idx']}: {r['ingredient_name']}, food_code: {r['food_code']}, data_type: {r['data_type']}")
    
    user_prompt = (
        f"Query: {text_query}\n\n"
        "Retrievals (index, ingredient_name, food_code, data_type):\n"
        + "\n".join(ref_lines)
        + "\n\n"
    )

    # Prefer model from config, then env, then safe default
    model_name = (cfg.get("rag_llm_model") or "gpt-4o-mini")
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()

    # If no API key, choose a robust fallback: pick the first retrieval and simple cook_type heuristic
    if not api_key:
        chosen = refs[0]
        cook_type = _heuristic_cook_type(chosen["description"])
        return chosen["idx"], chosen["description"], cook_type

    # Build ChatOpenAI with model aliasing and optional GPT-5 reasoning/verbosity
    # Accept common aliases: gpt40 -> gpt-4o, gpt4o-mini -> gpt-4o-mini, gpt5 -> gpt-5
    chosen_model = model_name or "gpt-4o-mini"
    alias_map = {
        "gpt40": "gpt-4o",
        "gpt-40": "gpt-4o",
        "gpt4o": "gpt-4o",
        "gpt4o-mini": "gpt-4o-mini",
        "gpt-4o-mini": "gpt-4o-mini",
        # gpt-5 effort aliases
        "gpt5-low": "gpt-5",
        "gpt5-medium": "gpt-5",
        "gpt5-high": "gpt-5",
        "gpt5-nano": "gpt-5-nano",
        "gpt-5-nano": "gpt-5-nano",
    }
    chosen_model = alias_map.get(chosen_model, chosen_model)
    # Only pass 'reasoning' for models that support it (e.g., gpt-5)
    _llm_kwargs: Dict[str, Any] = {
        "model": chosen_model,
        "temperature": 0.1,
        "top_p": 1,
        "openai_api_key": api_key,
        "model_kwargs": {"response_format": {"type": "json_object"}},
    }
    if chosen_model == "gpt-5":
        _llm_kwargs["reasoning"] = {"effort": "low"}
    # Verbosity support for GPT-5 series (Responses/Chat endpoint extra body)
    verbosity = (os.getenv("RAG_LLM_VERBOSITY", "") or "low").lower()
    if (chosen_model == "gpt-5") and verbosity in {"low", "medium", "high"}:
        # LangChain's ChatOpenAI supports extra_body for request payload
        _llm_kwargs["extra_body"] = {"text": {"verbosity": "low"}}

    llm = ChatOpenAI(**_llm_kwargs)

    try:
        resp = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ])
        raw_content = getattr(resp, "content", "") or ""
        
        # Normalize possible structured content blocks to a single string
        normalized: str = ""
        if isinstance(raw_content, list):
            parts: List[str] = []
            for block in raw_content:
                if isinstance(block, dict):
                    # Common OpenAI content blocks: {"type": "text", "text": "..."}
                    btype = block.get("type")
                    if btype in ("text", "output_text") and isinstance(block.get("text"), str):
                        parts.append(block["text"].strip())
                elif isinstance(block, str):
                    parts.append(block.strip())
            normalized = "\n\n".join(p for p in parts if p)
        else:
            normalized = (str(raw_content) if raw_content is not None else "").strip()

        if not normalized:
            raise ValueError("empty LLM content")
        
        fixed_normalized = clean_json_string(normalized)
        json_response = json.loads(fixed_normalized)
        
        idx = int(json_response.get("idx", 0))
        food_code = json_response.get("food_code", "")
        food_desc = json_response.get("ingredient_name", "")
        data_type = json_response.get("data_type", "")
        # cook_type = data.get("cook_type", "")

        # Validate outputs
        if not (0 <= idx < len(refs)):
            idx = 0
            food_desc = refs[0]["description"]
        if not food_desc:
            food_desc = refs[idx]["description"]

        cook_type_retrieved = _heuristic_cook_type(food_desc)
        cook_type_reference = _heuristic_cook_type(text_query)
        
        if cook_type_retrieved == cook_type_reference or cook_type_reference == "raw":
            retention_value = {}
            yield_value = 1.0
        elif cook_type_retrieved != cook_type_reference and cook_type_retrieved == "raw":
            retention_value, yield_value = retention_yield_calculation(vectordb_state, text_query, food_desc, cook_type_retrieved, cook_type_reference)

        if len(retention_value) == 0:
            retention_value = 1.0
            return parse_dicts_string(all_results[idx].metadata['nutrients'])
        
        results = parse_dicts_string(all_results[idx].metadata['nutrients'])
        final_results = []
        # Retention keys (snake_case) like 'calcium_ca', 'vitamin_c_total_ascorbic_acid', ...
        retention_keys = set(retention_value.keys())
        for result in results:
            normalized_name = normalize_nutrient_name(result["nutrient_name"])
            if normalized_name in retention_keys:
                factor = retention_value[normalized_name]
                result["value"] = result["value"] * factor * yield_value * weight / 100.0
            else:
                result["value"] = result["value"] * yield_value * weight / 100.0

            final_results.append(result)

        return final_results

    except Exception as e:
        # Print error details for visibility, then robust fallback
        logger.error(f"generate_llm_answer_with_references failed: {type(e).__name__}: {e}")
        # Robust fallback: choose first retrieval with heuristic cook_type
        chosen = refs[0]
        cook_type = _heuristic_cook_type(chosen["description"])
        return chosen["idx"], chosen["description"], cook_type


def _heuristic_cook_type(text: str) -> str:
    """
    Heuristic to guess cook method from a free‑text food description.

    Notes:
    - Returns short, normalized cook_type labels used elsewhere in the pipeline.
    - Tries to be order‑aware: more specific / distinctive patterns are checked first.
    """
    t = (text or "").lower()

    # --- High‑specificity / composite methods first ---
    # Pan‑boiled (explicit request)
    if any(k in t for k in ["pan-boiled", "pan boiled", "panboiled"]):
        return "pan_boiled"

    # Stir‑fry / sauté style
    if any(k in t for k in ["stir-fry", "stir fry", "stirfried", "saute", "sauté", "sauteed", "wok-fried", "wok fried"]):
        return "stir_fried"

    # Air‑fryer style
    if any(k in t for k in ["air-fry", "air fry", "air-fried", "airfried", "air fryer"]):
        return "air_fried"

    # Pressure / instant‑pot / multicooker
    if any(k in t for k in ["pressure cook", "pressure-cooked", "instant pot", "instapot", "multi-cooker", "multicooker"]):
        return "pressure_cooked"

    # Slow‑cook / crockpot
    if any(k in t for k in ["slow-cook", "slow cook", "slow-cooked", "crockpot", "crock pot"]):
        return "slow_cooked"

    # Poached
    if any(k in t for k in ["poach", "poached"]):
        return "poached"

    # Broiled
    if any(k in t for k in ["broil", "broiled"]):
        return "broiled"

    # --- Core cooking methods (with richer synonym lists) ---
    if any(k in t for k in ["grill", "grilled", "barbecue", "bbq", "chargrilled", "char-grilled"]):
        return "grilled"

    if any(k in t for k in ["bake", "baked", "oven-baked", "oven baked", "roast in oven"]):
        return "baked"

    if any(k in t for k in ["deep fried", "deep-fried", "deepfried", "fried in oil"]):
        return "deep_fried"

    if any(k in t for k in ["fry", "fried", "pan-fried", "pan fried", "shallow-fried", "shallow fried"]):
        return "pan_fried"

    if any(k in t for k in ["boil", "boiled", "boiling"]):
        return "boiled"

    if any(k in t for k in ["steam", "steamed", "steam-cooked", "steam cooked"]):
        return "steamed"

    if any(k in t for k in ["smoke", "smoked", "smokehouse"]):
        return "smoked"

    if any(k in t for k in ["roast", "roasted", "oven-roasted", "oven roasted"]):
        return "roasted"

    if any(k in t for k in ["braise", "braised"]):
        return "braised"

    # Generic "cooked" (explicit request) – use when text clearly indicates
    # that the food is not raw but no specific method is mentioned.
    if "cooked" in t or "well done" in t or "fully done" in t:
        return "cooked"

    # If nothing matches, assume raw / uncooked
    if any(k in t for k in ["raw", "uncooked", "sashimi", "tartare", "carpaccio"]):
        return "raw"

    # Fallback: ask an LLM for the most likely cook method when heuristics miss.
    try:
        system_prompt = """
                            You are a food ontology assistant.
                            Given a food/ingredient description, infer the most likely cook method.

                            Return strict JSON with exactly one key:
                            {"cook_type":"<value>"}

                            Allowed values:
                            raw, boiled, simmered, steamed, poached, blanched, baked, roasted, grilled, broiled,
                            pan_fried, deep_fried, stir_fried, pressure_cooked, slow_cooked, sous_vide, air_fried,
                            smoked, braised, pan_boiled, cooked

                            Guidelines:
                            - Use "raw" for items normally consumed uncooked.
                            - Use "cooked" when clearly cooked but specific method is unknown.
                            - For coffee/tea drinks without explicit cold terms, prefer "boiled".
                            - Be conservative and pick the most common preparation method.
                        """.strip()
        payload = {"food_text": text}
        raw_json, _cost_usd = llm_utils.invoke_llm(
            system_prompt=system_prompt,
            user_payload=payload,
            model_name="gpt-4o-mini",
            prompt_cache_retention="24h",
            output_schema=_CookTypeLLMOutput,
        )
        parsed = _CookTypeLLMOutput.model_validate_json(raw_json)
        llm_ct = str(parsed.cook_type or "").strip().lower().replace("-", "_").replace(" ", "_")
        allowed = {
            "raw", "boiled", "simmered", "steamed", "poached", "blanched", "baked",
            "roasted", "grilled", "broiled", "pan_fried", "deep_fried", "stir_fried",
            "pressure_cooked", "slow_cooked", "sous_vide", "air_fried", "smoked",
            "braised", "pan_boiled", "cooked",
        }
        if llm_ct in allowed:
            return llm_ct
    except Exception as e:
        logger.warning(f"_heuristic_cook_type LLM fallback failed for {text!r}: {e}")

    # Final safe fallback to avoid None propagation.
    return "raw"
    

def run_query_batch(
    vectordb_state, 
    text_queries: List[str], 
    k: int = 5, 
    fetch_k: int = 5, 
    weights: List[float] = None
) -> List[List[Dict[str, Any]]]:
    """
    Batch version of run_query.
    """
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

    k = int(os.getenv("TEXT_DEFAULT_K", 5))
    fetch_k = int(os.getenv("TEXT_DEFAULT_FETCH_K", 8))

    # Batch Embedding
    try:
        text_query_embeddings = vectordb_state["text_embedder"].embed_documents([t.strip() for t in text_queries])
    except Exception as e:
        logger.error(f"Batch embedding failed: {e}")
        return [[] for _ in text_queries]

    all_results_list = []

    # Vector Search + BM25 for each query
    # We loop here because Chroma/LangChain doesn't support batch MMR easily
    for i, (query, embedding) in enumerate(zip(text_queries, text_query_embeddings)):
        query = query.strip()
        query_results = []
        if query == "water":
            continue
        
        # MMR Search
        try:
            res_text_vector = _mmr_search_by_vector(
                vectordb_state["text_db"],
                embedding,
                k,
                fetch_k
            )
            res_text_vector = _exclude_market_acquisition(res_text_vector)
            if not res_text_vector:
                retry_vector = _mmr_search_by_vector(
                    vectordb_state["text_db"],
                    embedding,
                    10,
                    10
                )
                retry_vector = _exclude_market_acquisition(retry_vector[5:10])
                res_text_vector = retry_vector
            query_results.extend(res_text_vector)
            logger.info(f"Vector search found {len(res_text_vector)} relevant chunks for query: '{query}'")
        except Exception as e:
            logger.warning(f"Vector search failed for '{query}': {e}")

        # BM25 Search
        # try:
        #     res_text_bm25 = find_similar_text_via_bm25(
        #         vectordb_state["text_db"],
        #         query,
        #         2
        #     )
        #     query_results.extend(res_text_bm25)
        # except Exception as e:
        #     logger.warning(f"BM25 search failed for '{query}': {e}")
        
        all_results_list.append(query_results)

    logger.info(f"Batch search completed for {len(text_queries)} queries")
    # Batch LLM Selection & Calculation
    nutrient_results_list = generate_llm_answer_with_references_batch(
        vectordb_state, 
        text_queries, 
        all_results_list, 
        weights
    )
    
    return nutrient_results_list

    
def run_query(vectordb_state, text_query: str, k: int = 3, fetch_k: int = 5, weight: float = 100):
    """
    Run an ingredient text query against the vector DB, print matches and parsed nutrients.

    Returns the list of retrieved documents.
    """
    k = int(os.getenv("TEXT_DEFAULT_K", 6))
    fetch_k = int(os.getenv("TEXT_DEFAULT_FETCH_K", 10))
    text_query_embedding = vectordb_state["text_embedder"].embed_query(text_query.strip())
    res_text_vector = retry_with_logging(
        "find_similar_text_by_vector_via_state",
        find_similar_text_by_vector_via_state,
        vectordb_state["text_db"],
        text_query_embedding,
        k,
        fetch_k,
    )
    logger.info(f"Vector-by-embedding search found {len(res_text_vector)} results")
    all_results = []
    all_results.extend(res_text_vector)
    # res_text_bm25 = retry_with_logging(
    #             "find_similar_text_via_bm25",
    #             find_similar_text_via_bm25,
    #             vectordb_state["text_db"],
    #             text_query.strip(),
    #             2  # k parameter for number of results
    #             )
    # all_results.extend(res_text_bm25)
    nutrient_results = generate_llm_answer_with_references(vectordb_state, text_query, all_results, weight)
    return nutrient_results


# -------- Public API for programmatic use --------
_CACHED_STATE = None

def get_vectordb_state() -> Dict[str, Any]:
    """
    Create or reuse a cached vectordb_state containing:
      - text_embedder
      - text_db
      - yield_db
      - retention_db
      - redis_client
      - redis_client_recipe
      - redis_client_allergen

    Environment variables (optional):
      - OPENAI_API_KEY
      - TEXT_DB_DIR
      - YIELD_DB_DIR
      - RETENTION_DB_DIR
      - RAG_EMBEDDING_MODEL (fallback for embedding_model)
      - REDIS_HOST (default: localhost)
      - REDIS_PORT (default: 6379)
      - REDIS_PASSWORD (optional)
      - CACHE_EXPIRY (default: 86400 seconds = 24 hours)
    """
    global _CACHED_STATE
    if _CACHED_STATE is not None:
        return _CACHED_STATE

    # Redis Connection
    REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
    REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
    CACHE_EXPIRY = int(os.getenv("CACHE_EXPIRY", 86400))  # Default 24 hours
    REDIS_PASSWORD = os.getenv("REDIS_PASSWORD")  # None if not set

    # Connect to Redis - Only pass password if it exists
    if REDIS_PASSWORD:
        redis_client = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=0,
            decode_responses=True,
            password=REDIS_PASSWORD,
        )
        redis_client_ingredient = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=1,
            decode_responses=True,
            password=REDIS_PASSWORD,
        )

        redis_client_food = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=2,
            decode_responses=True,
            password=REDIS_PASSWORD,
        )

        redis_client_diet = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=3,
            decode_responses=True,
            password=REDIS_PASSWORD,
        )

        redis_client_total = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=4,
            decode_responses=True,
            password=REDIS_PASSWORD,
        )

        # Dedicated DB for allergen labeling cache
        redis_client_allergen = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=7,
            decode_responses=True,
            password=REDIS_PASSWORD,
        )

        # Dedicated DB for serving size cache
        redis_serving_size = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=5,
            decode_responses=True,
            password=REDIS_PASSWORD,
        )

        # Dedicated DB for recipe generation cache
        redis_client_recipe = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=6,
            decode_responses=True,
            password=REDIS_PASSWORD,
        )
    else:
        redis_client = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=0,
            decode_responses=True,
        )
        redis_client_ingredient = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=1,
            decode_responses=True,
        )
        redis_client_food = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=2,
            decode_responses=True,
        )
        redis_client_diet = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=3,
            decode_responses=True,
        )
        redis_client_total = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=4,
            decode_responses=True,
        )
        redis_client_allergen = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=7,
            decode_responses=True,
        )
        redis_serving_size = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=5,
            decode_responses=True,
        )

        redis_client_recipe = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=6,
            decode_responses=True,
        )

    model = os.getenv("RAG_EMBEDDING_MODEL", "text-embedding-3-small")
    embedder = OpenAITextEmbeddings(model_name=model, api_key=os.getenv("OPENAI_API_KEY"))

    # Resolve directories (env → defaults)
    base_dir = Path(os.getenv("CHROMA_DB_DIR", "/data/chroma"))
    # base_dir = Path(__file__).resolve().parents[1]  # project root
    default_text_dir = base_dir / "data" / "vectorDBs" / "chromadb_init_without_branded_food"
    default_yield_dir = base_dir / "data" / "vectorDBs" / "chromadb_yield"
    default_retention_dir = base_dir / "data" / "vectorDBs" / "chromadb_retention"
    default_portion_dir = base_dir / "data" / "vectorDBs" / "chromadb_portion"


    text_dir = Path(os.getenv("TEXT_DB_DIR", str(default_text_dir)))
    yield_dir = Path(os.getenv("YIELD_DB_DIR", str(default_yield_dir)))
    retention_dir = Path(os.getenv("RETENTION_DB_DIR", str(default_retention_dir)))
    portion_dir = Path(os.getenv("PORTION_DB_DIR", str(default_portion_dir)))
    
    text_db = Chroma(
        persist_directory=str(text_dir),
                    collection_name="food_description",
                    embedding_function=embedder,
                )
    
    yield_db = Chroma(
        persist_directory=str(yield_dir),
        collection_name="yield",
        embedding_function=embedder,
    )
    
    retention_db = Chroma(
        persist_directory=str(retention_dir),
        collection_name="retention",
        embedding_function=embedder,
    )
    
    portion_db = Chroma(
        persist_directory=str(portion_dir),
        collection_name="portion",
        embedding_function=embedder,
    )
    # This file lives in <project_root>/RAG/rag_system.py
    # so the project root is one level up.
    project_root = Path(os.getenv( "DATASET_DIR", "/dataset"))
    json_path = project_root / "search_dataset.json"

    with json_path.open("r", encoding="utf-8") as f:
        search_dataset = json.load(f)
   
    # search_dataset is a dict: { "Food name": {"data_type": ..., "fdc_id": ...}, ... }
    food_names = list(search_dataset.keys())   # all food names
    lowercase_food_names = [name.lower() for name in food_names]

    _CACHED_STATE = {
        "text_embedder": embedder,
        "text_db": text_db,
        "yield_db": yield_db,
        "retention_db": retention_db,
        "portion_db": portion_db,
        "redis_client": redis_client,
        "redis_client_food": redis_client_food,
        "redis_client_ingredient": redis_client_ingredient,
        "redis_client_diet": redis_client_diet,
        "redis_client_total": redis_client_total,
        "redis_client_allergen": redis_client_allergen,
        "redis_serving_size": redis_serving_size,
        "redis_client_recipe": redis_client_recipe,
        "search_dataset": search_dataset,
        "food_names": food_names,
        "lowercase_food_names": lowercase_food_names,
    }
    return _CACHED_STATE


def query_ingredient_nutrients(
    ingredient_description: str,
    weight_grams: float = 100.0,
) -> List[Dict[str, Any]]:
    """
    High-level function to query nutrients for a single ingredient description.
    Returns a list of dicts with keys: nutrient_name, value, unit.
    """
    state = get_vectordb_state()
    results = run_query(state, ingredient_description, weight=float(weight_grams))
    return results


def query_ingredient_nutrients_batch(
    ingredient_descriptions: List[str],
    weights_grams: List[float] = None,
) -> List[List[Dict[str, Any]]]:
    """
    High-level function to query nutrients for a batch of ingredient descriptions.
    Returns a list of lists of dicts (one list of nutrients per ingredient).

    Features:
    - Deduplicates ingredients with same name by summing weights
    - Checks Redis cache for existing queries
    - Only processes non-cached ingredients through LLM
    """
    state = get_vectordb_state()
    redis_client = state["redis_client"]

    if weights_grams is None:
        weights_grams = [100.0] * len(ingredient_descriptions)
        
    if len(weights_grams) != len(ingredient_descriptions):
        # adjust weights to match queries length
        if len(weights_grams) < len(ingredient_descriptions):
            weights_grams.extend([100.0] * (len(ingredient_descriptions) - len(weights_grams)))
        else:
            weights_grams = weights_grams[:len(ingredient_descriptions)]    

    # Step 1: Group ingredients by name and sum weights for duplicates
    ingredient_groups = {}
    for desc, weight in zip(ingredient_descriptions, weights_grams):
        desc = desc.strip()
        if desc in ingredient_groups:
            ingredient_groups[desc] += weight
        else:
            ingredient_groups[desc] = weight

    # Step 2: Check cache for each unique ingredient
    cached_results = {}
    uncached_queries = []
    uncached_weights = []

    for ingredient, weight in ingredient_groups.items():
        if ingredient == "water":
            continue
        stored_state = redis_client.hgetall(ingredient)
        if stored_state:
            # Parse cached data and reprocess with current weight
            try:
                full_doc = json.loads(stored_state.get("full_doc", "{}"))
                retention_value_str = json.loads(stored_state.get("retention_value", "{}"))
                yield_value = float(stored_state.get("yield_value", "1.0"))

                # Parse retention_value from string if needed
                if isinstance(retention_value_str, str):
                    retention_value = eval(retention_value_str) if retention_value_str != "{}" else {}
                else:
                    retention_value = retention_value_str or {}

                # Reapply nutrient calculation logic for cached data
                results = parse_dicts_string(full_doc['nutrients'])
                cook_type_retrieved = stored_state.get("cook_type_retrieved", "")
                cook_type_reference = stored_state.get("cook_type_reference", "")
                text = f"*********Query: {ingredient} ----> Retrieved_food: {full_doc['description']} ---> whose code is {full_doc['fdc_id']} and Data type is: {full_doc['data_type']} ------>  cook type for reference food is {cook_type_reference} ---------> cook type for retrieved food is: {cook_type_retrieved} ---------> yield is: {yield_value} ------> retention is: {retention_value} -------> nutrient per 100gr for retrieved food is: {results} \n\n"
                logger.info(text)
                # Apply factors (same logic as in generate_llm_answer_with_references_batch)
                final_results_for_query = []
                retention_keys = set(retention_value.keys()) if retention_value else set()

                for result in results:
                    normalized_name = normalize_nutrient_name(result["nutrient_name"])
                    if normalized_name in retention_keys:
                        factor = retention_value[normalized_name]
                        result["value"] = result["value"] * factor * yield_value * weight / 100.0
                    else:
                        result["value"] = result["value"] * yield_value * weight / 100.0

                    final_results_for_query.append(result)

                cached_results[ingredient] = final_results_for_query

            except Exception as e:
                logger.warning(f"Failed to process cached data for '{ingredient}': {e}")
                uncached_queries.append(ingredient)
                uncached_weights.append(weight)
        else:
            uncached_queries.append(ingredient)
            uncached_weights.append(weight)

    logger.info(f"Cache status: {len(cached_results)} cached, {len(uncached_queries)} to process")

    # Step 3: Process uncached queries if any
    new_results = {}
    if uncached_queries:
        logger.info(f"Processing {len(uncached_queries)} uncached queries...")
        batch_results = run_query_batch(state, uncached_queries, weights=uncached_weights)

        # Store results in new_results dict
        for query, result in zip(uncached_queries, batch_results):
            new_results[query] = result
    else:
        logger.info("All queries served from cache!")

    # Step 4: Combine results in original order
    final_results = []
    for original_desc in ingredient_descriptions:
        original_desc = original_desc.strip()

        if original_desc in cached_results:
            # Use processed cached result
            final_results.append(cached_results[original_desc])
        else:
            # Use new result from batch processing
            final_results.append(new_results.get(original_desc, []))

    return final_results


if __name__ == "__main__":

    # Example of batch usage
    queries = ["7up", "coca", "banana", "mozarella cheese"]
    weights = [100, 200, 150]
        
    logger.info(f"running batch query for: {queries}")
    batch_results = query_ingredient_nutrients_batch(queries, weights)
    
    for q, res in zip(queries, batch_results):
        logger.info(f"--- Results for {q} ---")
        # Log first few nutrients as sample
        logger.info(json.dumps(res[:5], indent=2))


 # allowed = {
        #     "raw", "boiled", "simmered", "steamed", "poached", "blanched",
        #     "baked", "roasted", "grilled", "broiled", "pan_fried", "deep_fried",
        #     "stir_fried", "pressure_cooked", "slow_cooked", "sous_vide",
        #     "air_fried", "smoked", "braised"
        # }