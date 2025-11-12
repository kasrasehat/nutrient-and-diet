
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import os

import numpy as np
from PIL import Image
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores.utils import filter_complex_metadata

# ---- Added imports for Monta embedder ----
from typing import Optional
import yaml  # type: ignore
import sys as _sys
from pathlib import Path as _Path
import ast
from openai import OpenAI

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
                    print(f"✓ Loaded .env from: {env_path}")
                    env_loaded = True
                    break
                else:
                    print(f"⚠️  .env file found at {env_path} but no variables loaded")
            except Exception as e:
                print(f"⚠️  Error loading .env from {env_path}: {e}")
        else:
            print(f"🐛 DEBUG: .env not found at: {env_path}")

    if not env_loaded:
        print("⚠️  No .env file found. Please ensure .env exists with required variables")
        print("   Expected locations:")
        for path in possible_env_paths:
            print(f"   - {path}")

    return env_loaded

# Initialize environment loading
load_environment()

# ---------------- Embedding Interfaces ----------------

class OpenAITextEmbeddings:
    """LangChain-style embeddings for text using OpenAI's text-embedding-ada-002."""
    def __init__(self, model_name: str = "text-embedding-3-small", api_key: Optional[str] = None):
        resolved_key = self._resolve_api_key(explicit_key=api_key)
        # Mask the API key for security
        masked_key = resolved_key[:8] + "..." + resolved_key[-4:] if len(resolved_key) > 12 else resolved_key
        print(f"✓ OpenAI client initialized with key: {masked_key}")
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
        return self.embeddings.embed_documents(texts)

    def embed_query(self, text: str) -> List[float]:
        return self.embeddings.embed_query(text)

def find_similar_text_by_vector_via_state(state_db: Chroma, text_query_embedding: List[float], k: int, fetch_k: np.int_):
    return _mmr_search_by_vector(state_db, text_query_embedding, k, fetch_k)

def _mmr_search_by_vector(
    vectordb: Chroma,
    embedding: List[float],
    k: int,
    fetch_k: int,
):
    """MMR search using a precomputed embedding vector for efficiency."""
    docs = vectordb.max_marginal_relevance_search_by_vector(embedding, k=k, fetch_k=fetch_k)
    return list(docs)


 # Helper function for retry logic with comprehensive error logging
def retry_with_logging(func_name, func, *args, **kwargs):
    max_retries = 3
    last_error = None
    last_error_context = {}

    for attempt in range(1, max_retries + 1):
        try:
            print(f"🐛 DEBUG: {func_name} - Attempt {attempt}/{max_retries}")
            if args:
                print(f"   Args: {[str(arg)[:100] + '...' if len(str(arg)) > 100 else str(arg) for arg in args]}")
            if kwargs:
                print(f"   Kwargs: {kwargs}")

            result = func(*args, **kwargs)
            print(f"✅ DEBUG: {func_name} - Attempt {attempt} succeeded")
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

            print(f"\n❌ {func_name} - ATTEMPT {attempt} FAILED")
            print(f"   Error Type: {error_context['error_type']}")
            print(f"   Error Message: {error_context['error_message']}")
            print(f"   Function: {error_context['function']}")
            print(f"   Args Count: {error_context['args_count']}")
            print(f"   Kwargs Keys: {error_context['kwargs_keys']}")
            print(f"   Full Traceback:")
            traceback_lines = error_context['traceback'].split('\n')
            for line in traceback_lines:
                print(f"     {line}")

            if attempt == max_retries:
                print(f"🚫 {func_name} - MAX RETRIES EXCEEDED after {max_retries} attempts")
                print(f"   Final Error Summary:")
                print(f"     Type: {error_type}")
                print(f"     Message: {str(e)}")
                print(f"     Function: {func_name}")
                raise e  # Re-raise the last error
            else:
                print(f"🔄 {func_name} - RETRYING: Attempt {attempt + 1} in 2 seconds...")
                import time
                time.sleep(2)
                continue

    # This should never be reached
    raise last_error

def generate_llm_answer_with_references(text_query: str, all_results: List[Any]):
    """
    Ask an LLM to pick the best matching retrieval and infer a plausible cook_type.

    Input:
      - text_query: user query string (ingredient or food description)
      - all_results: list of LangChain Document objects (from Chroma search)

    Output:
      - (idx, food_desc, cook_type) where:
           idx: integer index of the chosen retrieval (0-based, as shown to the model)
           food_desc: chosen retrieval's description text
           cook_type: one of the allowed cook methods
    """
    # Build compact references: index + description only
    refs = []
    for i, d in enumerate(all_results):
        md = getattr(d, "metadata", {}) or {}
        desc = md.get("description") or md.get("_index_col") or ""
        if not isinstance(desc, str):
            desc = str(desc)
        refs.append({"idx": i, "description": desc})

    # If nothing to choose from, fallback immediately
    if not refs:
        return 0, "", "raw"

    # System prompt with strict instructions and allowed cook types
    system_prompt = (
        "You are a precise culinary assistant. Given a user query and a small list of retrieved food descriptions, "
        "select the single best matching item and infer a likely cook_method.\n"
        "Return strict JSON only with keys: idx (integer), food_desc (string), cook_type (string).\n"
        "Valid cook_type values:\n"
        "[raw, boiled, simmered, steamed, poached, blanched, baked, roasted, grilled, broiled, "
        "pan_fried, deep_fried, stir_fried, pressure_cooked, slow_cooked, sous_vide, air_fried, smoked, braised]\n"
        "Rules:\n"
        "- idx MUST correspond to the provided index of the chosen retrieval.\n"
        "- food_desc MUST be exactly the description of the chosen retrieval (verbatim).\n"
        "- If no cooking is implied, use cook_type='raw'.\n"
        "- Do not add fields. Do not output explanations.\n"
    )

    # User message with query and references
    # Keep it concise to avoid hitting token limits
    ref_lines = []
    for r in refs:
        ref_lines.append(f"{r['idx']}: {r['description']}")
    user_prompt = (
        f"Query: {text_query}\n\n"
        "Retrievals (index: description):\n"
        + "\n".join(ref_lines)
        + "\n\nReturn JSON now."
    )

    model_name = os.getenv("RAG_LLM_MODEL", "gpt-5")
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()

    # If no API key, choose a robust fallback: pick the first retrieval and simple cook_type heuristic
    if not api_key:
        chosen = refs[0]
        cook_type = _heuristic_cook_type(chosen["description"])
        return chosen["idx"], chosen["description"], cook_type

    client = OpenAI(api_key=api_key)

    try:
        resp = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
        )
        content = resp.choices[0].message.content
        data = json.loads(content)
        idx = int(data.get("idx", 0))
        food_desc = data.get("food_desc", "")
        cook_type = data.get("cook_type", "raw")

        # Validate outputs
        if not (0 <= idx < len(refs)):
            idx = 0
            food_desc = refs[0]["description"]
        if not food_desc:
            food_desc = refs[idx]["description"]

        allowed = {
            "raw", "boiled", "simmered", "steamed", "poached", "blanched",
            "baked", "roasted", "grilled", "broiled", "pan_fried", "deep_fried",
            "stir_fried", "pressure_cooked", "slow_cooked", "sous_vide",
            "air_fried", "smoked", "braised"
        }
        if cook_type not in allowed:
            cook_type = _heuristic_cook_type(food_desc)

        return idx, food_desc, cook_type

    except Exception:
        # Robust fallback: choose first retrieval with heuristic cook_type
        chosen = refs[0]
        cook_type = _heuristic_cook_type(chosen["description"])
        return chosen["idx"], chosen["description"], cook_type


def _heuristic_cook_type(text: str) -> str:
    """Very simple heuristic to guess cook method from description text."""
    t = (text or "").lower()
    if any(k in t for k in ["grill", "grilled"]):
        return "grilled"
    if any(k in t for k in ["bake", "baked", "oven"]):
        return "baked"
    if any(k in t for k in ["fry", "fried", "pan-fried", "pan fried"]):
        return "pan_fried"
    if any(k in t for k in ["deep fried", "deep-fried"]):
        return "deep_fried"
    if any(k in t for k in ["boil", "boiled"]):
        return "boiled"
    if "steam" in t:
        return "steamed"
    if "smoked" in t:
        return "smoked"
    if "roast" in t:
        return "roasted"
    if "braise" in t or "braised" in t:
        return "braised"
    return "raw"
    
def run_query(vectordb_state, text_query: str, k: int = 3, fetch_k: int = 5):
    """
    Run an ingredient text query against the vector DB, print matches and parsed nutrients.

    Returns the list of retrieved documents.
    """
    k = int(os.getenv("TEXT_DEFAULT_K", 3))
    fetch_k = int(os.getenv("TEXT_DEFAULT_FETCH_K", 5))
    text_query_embedding = vectordb_state["text_embedder"].embed_query(text_query.strip())
    res_text_vector = retry_with_logging(
        "find_similar_text_by_vector_via_state",
        find_similar_text_by_vector_via_state,
        vectordb_state["text_db"],
        text_query_embedding,
        k,
        fetch_k,
    )
    all_results = []
    all_results.extend(res_text_vector)
    idx, food_desc, cook_type = generate_llm_answer_with_references(text_query, all_results)
    print(all_results)
    for i in range(len(res_text_vector)):
        parsed_results = parse_dicts_string(res_text_vector[i].metadata['nutrients'])
        print(res_text_vector[i].metadata['description'])
        for nut in parsed_results:
            if nut['value'] != 0.0:
                print(f"nutrient: {nut['nutrient_name']}, value: {nut['value']}, unit: {nut['unit']}")
        print("+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")
    return res_text_vector


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--openai-api-key", default=None, help="OpenAI API key override (optional)")
    ap.add_argument("--embedding-model", default="text-embedding-3-small",
                    choices=["text-embedding-3-small", "text-embedding-3-large"],
                    help="OpenAI embeddings model to use (default: text-embedding-3-small).")
    args = ap.parse_args()

    text_query = "olive oil"
    embedder = OpenAITextEmbeddings(model_name=args.embedding_model, api_key=args.openai_api_key)
    db_dir = "F:/my codes py/ai-services/data/vectorDBs/chromadb_init_without_branded_food"
    text_db = Chroma(
                    persist_directory=db_dir,
                    collection_name="food_description",
                    embedding_function=embedder,
                )
    vectordb_state = {
                "text_embedder": embedder,
                "text_db": text_db
            }            

    
    run_query(vectordb_state, text_query)


