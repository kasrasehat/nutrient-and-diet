import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import os
import gc
import time
import numpy as np
from PIL import Image
from tqdm import tqdm

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings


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
    def __init__(self, model_name: str = "text-embedding-3-large", api_key: Optional[str] = None):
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

# ---------------- Utilities ----------------

def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _peek_first_char(path: Path) -> str:
    """Return the first non-whitespace character of the file."""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            while True:
                char = f.read(1)
                if not char:
                    return ""
                if not char.isspace():
                    return char
    except Exception:
        return ""


def _count_items(path: Path) -> int:
    """Count total items (JSON array length OR lines in JSONL) for progress reporting."""
    first_char = _peek_first_char(path)
    try:
        if first_char == "[":
            # It's a JSON array. For <1GB files, json.load is fast enough.
            with path.open("r", encoding="utf-8", errors="replace") as f:
                data = json.load(f)
                if isinstance(data, list):
                    return len(data)
                return 0
        else:
            # Assume JSONL
            with path.open("r", encoding="utf-8", errors="replace") as f:
                return sum(1 for _ in f)
    except Exception:
        return 0


def _error_log_path(input_path: Path) -> Path:
    """Derive an error log file path next to the input file."""
    # Avoid with_suffix with multiple dots (invalid). Use stem + custom suffix.
    return input_path.with_name(f"{input_path.stem}.errors.log")


def _log_error(message: str, error_file: Path) -> None:
    """Log errors to console and append to an error file."""
    print(f"❌ {message}")
    try:
        with error_file.open("a", encoding="utf-8") as ef:
            ef.write(message.rstrip() + "\n")
    except Exception:
        # Last-resort: ignore file logging failures
        pass


def _collection_doc_count(vdb: Chroma, collection_name: str) -> int:
    """Attempt to get existing document count from Chroma collection."""
    # Prefer using the underlying chroma collection when available
    try:
        col = getattr(vdb, "_collection", None)
        if col is not None and hasattr(col, "count"):
            return int(col.count())
    except Exception:
        pass
    # Fallback via client lookup
    try:
        client = getattr(vdb, "_client", None)
        if client is not None and hasattr(client, "get_collection"):
            col2 = client.get_collection(collection_name)
            # Some versions expose count() or len(get(...))
            if hasattr(col2, "count"):
                return int(col2.count())
            # Last resort (less efficient): fetch ids and count
            if hasattr(col2, "get"):
                got = col2.get(include=[])
                ids = got.get("ids") or []
                return len(ids)
    except Exception:
        pass
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="F:/my codes py/ai-services/data/complete/branded_soda.json", help="Path to chunks (JSON array or JSONL).")
    ap.add_argument("--db-dir", default="F:/my codes py/ai-services/data/vectorDBs/chromadb_init_without_branded_food", help="Chroma persistence directory.")
    ap.add_argument("--collection-name", default="food_description", help="Override collection name.")
    ap.add_argument("--index-col", default="description", choices=["description"],
                    help="Which column to index. If omitted, you will be prompted.")
    ap.add_argument("--openai-api-key", default=None, help="OpenAI API key override (optional)")
    ap.add_argument("--batch-size", type=int, default=5000, help="Number of JSONL rows to process per batch.")
    ap.add_argument("--embedding-model", default="text-embedding-3-small",
                    choices=["text-embedding-3-small", "text-embedding-3-large"],
                    help="OpenAI embeddings model to use (default: text-embedding-3-small).")
    args = ap.parse_args()

    index_col = args.index_col
    if not index_col:
        print("Choose index column")

    chunks_path = Path(args.chunks)
    db_dir = Path(args.db_dir)
    db_dir.mkdir(parents=True, exist_ok=True)  
    print(f"→ Using collection_name = {args.collection_name}")

    error_file = _error_log_path(chunks_path)
    # Start fresh error log per run
    try:
        if error_file.exists():
            error_file.unlink()
    except Exception:
        pass

    embedder = OpenAITextEmbeddings(model_name=args.embedding_model, api_key=args.openai_api_key)
    print(f"→ Using embeddings model: {embedder.embeddings.model}")

    collection_name = args.collection_name or f"chunks_{index_col}"
    # Initialize or load existing collection (safe for incremental adds)
    vectordb = Chroma(
        collection_name=collection_name,
        embedding_function=embedder,
        persist_directory=str(db_dir),
    )

    # Stream file in batches to avoid high RAM usage
    total_docs = 0  # number of docs added in THIS run
    batch_num = 0
    batch_size = max(1, int(args.batch_size))

    # Checkpoint: get how many docs already exist, and resume from there
    existing_docs = _collection_doc_count(vectordb, collection_name)
    if existing_docs > 0:
        print(f"↩️  Resume detected: collection already has {existing_docs} docs. Will skip previously ingested docs.")
    processed_docs = 0  # number of valid docs we've iterated over from the source so far (including skipped)

    def _yield_batches(path: Path, size: int, pbar: tqdm, error_log: Path):
        first_char = _peek_first_char(path)

        if first_char == "[":
            # Handle JSON array
            try:
                with path.open("r", encoding="utf-8", errors="replace") as f:
                    data = json.load(f)
                
                if not isinstance(data, list):
                    _log_error("File starts with '[', but root is not a list.", error_log)
                    return

                # Iterate in chunks
                for i in range(0, len(data), size):
                    chunk = data[i : i + size]
                    # Fake line numbers for compatibility
                    chunk_indices = list(range(i + 1, i + len(chunk) + 1))
                    
                    # pbar update needs to happen per item if unit='line'/'item'
                    pbar.update(len(chunk))
                    
                    yield chunk, chunk_indices
            except Exception as e:
                _log_error(f"Failed to parse JSON array: {e}", error_log)
        else:
            # Handle JSONL
            batch_rows: List[Dict[str, Any]] = []
            batch_line_nums: List[int] = []
            with path.open("r", encoding="utf-8", errors="replace") as f:
                for line_num, line in enumerate(f, start=1):
                    raw = line
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        batch_rows.append(obj)
                        batch_line_nums.append(line_num)
                    except Exception as e:
                        _log_error(f"JSON parse error at line {line_num}: {e}", error_log)
                    finally:
                        pbar.update(1)
                    if len(batch_rows) >= size:
                        yield batch_rows, batch_line_nums
                        batch_rows, batch_line_nums = [], []
                if batch_rows:
                    yield batch_rows, batch_line_nums

    def _add_with_retries(db: Chroma, documents: List[Document], error_log: Path, max_retries: int = 3) -> bool:
        for attempt in range(1, max_retries + 1):
            try:
                db.add_documents(documents)
                return True
            except Exception as e:
                wait_s = min(30, 5 * attempt)
                _log_error(f"add_documents failed (attempt {attempt}/{max_retries}): {e}. Retrying in {wait_s}s...", error_log)
                time.sleep(wait_s)
        _log_error("Giving up on this batch after repeated failures in add_documents.", error_log)
        return False

    def _persist_with_retries(db: Chroma, error_log: Path, max_retries: int = 3) -> bool:
        for attempt in range(1, max_retries + 1):
            try:
                db.persist()
                return True
            except Exception as e:
                wait_s = min(30, 5 * attempt)
                _log_error(f"persist failed (attempt {attempt}/{max_retries}): {e}. Retrying in {wait_s}s...", error_log)
                time.sleep(wait_s)
        _log_error("Giving up on persisting after repeated failures.", error_log)
        return False

    total_items = _count_items(chunks_path)
    if total_items <= 0:
        print("⚠️  Could not determine total item count; progress bar will show processed items only.")
        total_items = None  # type: ignore

    with tqdm(total=total_items, desc="Processing file", unit="item") as pbar:
        for batch_rows, batch_line_nums in _yield_batches(chunks_path, batch_size, pbar, error_file):
            batch_num += 1
            # Build Documents with page_content = column we embed.
            docs: List[Document] = []
            for r, line_no in zip(batch_rows, batch_line_nums):
                try:
                    val = (r.get(index_col) or "").strip()
                    if not val:
                        continue
                    page_content = val

                    # Start with all fields from the record and add custom fields
                    raw_meta = dict(r)
                    raw_meta["_index_col"] = index_col
                    raw_meta["_source_line"] = line_no

                    # Simplify metadata: keep only simple types; convert lists to comma-separated strings
                    meta: Dict[str, Any] = {}
                    for k, v in raw_meta.items():
                        if isinstance(v, (str, int, float, bool)) or v is None:
                            meta[k] = v
                        elif isinstance(v, list):
                            try:
                                meta[k] = ", ".join(str(x) for x in v)
                            except Exception:
                                continue
                        # Skip dicts and other complex types

                    docs.append(Document(page_content=page_content, metadata=meta))
                except Exception as e:
                    _log_error(f"Doc build error at line {line_no}: {e}", error_file)

            if not docs:
                print(f"Batch {batch_num}: no valid documents, skipping.")
                # Free memory
                del batch_rows
                gc.collect()
                continue

            if not docs:
                # Nothing to add after slicing (edge case)
                del batch_rows, batch_line_nums
                gc.collect()
                continue

            added_ok = _add_with_retries(vectordb, docs, error_file)
            if added_ok:
                _persist_with_retries(vectordb, error_file)
            else:
                _log_error("Skipping persist because add_documents failed for this batch.", error_file)
                # Free memory and continue to next batch
                del docs
                del batch_rows
                gc.collect()
                continue

            total_docs += len(docs)
            print(f"✓ Batch {batch_num}: added {len(docs)} docs (total={total_docs})")

            # Free memory aggressively
            del docs
            del batch_rows, batch_line_nums
            gc.collect()

    if total_docs == 0:
        raise SystemExit("No valid documents to index (check your data and chosen index column).")

    print(f"✅ Built/updated collection '{collection_name}' with {total_docs} docs at {db_dir}")


if __name__ == "__main__":
    main()