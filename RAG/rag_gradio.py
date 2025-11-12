import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings


def load_environment() -> bool:
    """Load environment variables from likely .env locations."""
    script_dir = Path(__file__).parent
    possible_env_paths = [
        script_dir.parent / ".env",
        script_dir / ".env",
        Path.cwd() / ".env",
    ]
    env_loaded = False
    for env_path in possible_env_paths:
        if env_path.exists():
            try:
                result = load_dotenv(env_path, override=True)
                if result:
                    print(f"✓ Loaded .env from: {env_path}")
                    env_loaded = True
                    break
                else:
                    print(f"⚠️  .env file found at {env_path} but no variables loaded")
            except Exception as e:
                print(f"⚠️  Error loading .env from {env_path}: {e}")
        else:
            pass
    if not env_loaded:
        print("⚠️  No .env file found. Proceeding with OS environment variables.")
    return env_loaded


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


class RagService:
    def __init__(
        self,
        db_dir: str,
        collection_name: str = "food_description",
        embedding_model: str = "text-embedding-3-small",
        openai_api_key: Optional[str] = None,
    ):
        key = (openai_api_key or os.getenv("OPENAI_API_KEY") or "").strip()
        if not key:
            raise ValueError("OPENAI_API_KEY is not set. Provide via env or argument.")
        self.embedder = OpenAIEmbeddings(model=embedding_model, openai_api_key=key)
        self.db = Chroma(
            persist_directory=db_dir,
            collection_name=collection_name,
            embedding_function=self.embedder,
        )

    def search_ingredient(
        self, query: str, k: int = 1, fetch_k: int = 1
    ) -> Tuple[List[List[Any]], str]:
        """
        Search the vector DB and return a flattened table of nutrients plus a debug markdown.
        """
        query = (query or "").strip()
        if not query:
            return [], "Please enter an ingredient name."

        docs = self.db.max_marginal_relevance_search(query, k=k, fetch_k=fetch_k)
        table_rows: List[List[Any]] = []
        debug_lines = []
        for idx, d in enumerate(docs, start=1):
            md = d.metadata or {}
            description_raw = md.get("description") or md.get("_index_col") or ""
            # Ensure plain string for the table
            description = description_raw if isinstance(description_raw, str) else json.dumps(description_raw, ensure_ascii=False)
            nutrients_raw = md.get("nutrients", "")
            parsed = parse_dicts_string(nutrients_raw)
            shown = 0
            for item in parsed:
                # Normalize keys that may vary in your data
                name = (
                    item.get("nutrient_name")
                    or item.get("nutrientName")
                    or item.get("name")
                    or ""
                )
                unit = item.get("unit", "")
                # Coerce to primitives for the table and filter zero/invalid values
                try:
                    value_num = float(item.get("value", 0) or 0)
                except Exception:
                    value_num = 0.0
                if value_num > 0:
                    name_str = name if isinstance(name, str) else json.dumps(name, ensure_ascii=False)
                    unit_str = unit if isinstance(unit, str) else json.dumps(unit, ensure_ascii=False)
                    table_rows.append([description, name_str, value_num, unit_str])
                    shown += 1
            debug_lines.append(
                f"Match {idx}: description={description!r}, nutrients_shown={shown}"
            )
        debug_md = "Results:\n\n" + "\n".join(f"- {ln}" for ln in debug_lines)
        return table_rows, debug_md


def build_ui(service: RagService):
    with gr.Blocks(title="RAG Ingredient Lookup") as demo:
        gr.Markdown("## Ingredient Nutrient Lookup")
        with gr.Row():
            query = gr.Textbox(
                label="Ingredient name",
                placeholder="e.g., olive oil",
                lines=1,
            )
        with gr.Row():
            send = gr.Button("Send", variant="primary")
        with gr.Row():
            table = gr.Dataframe(
                headers=["match_description", "nutrient", "value", "unit"],
                datatype=["str", "str", "number", "str"],
                wrap=True,
                row_count=(0, "dynamic"),
                label="Matched Nutrients",
            )
        with gr.Row():
            debug = gr.Markdown()

        def on_submit(q: str):
            rows, dbg = service.search_ingredient(q)
            return rows, dbg

        send.click(fn=on_submit, inputs=[query], outputs=[table, debug])
    return demo


def main():
    load_environment()
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--db-dir",
        default=os.getenv(
            "RAG_DB_DIR",
            "F:/my codes py/ai-services/data/vectorDBs/chromadb_init_without_branded_food",
        ),
        help="Chroma persistence directory.",
    )
    ap.add_argument(
        "--collection-name",
        default=os.getenv("RAG_COLLECTION_NAME", "food_description"),
        help="Chroma collection name.",
    )
    ap.add_argument(
        "--embedding-model",
        default=os.getenv("RAG_EMBEDDING_MODEL", "text-embedding-3-small"),
        choices=["text-embedding-3-small", "text-embedding-3-large"],
    )
    ap.add_argument("--openai-api-key", default=None, help="OpenAI API key override")
    ap.add_argument("--server-port", type=int, default=7860)
    ap.add_argument("--server-host", default="127.0.0.1")
    args = ap.parse_args()

    service = RagService(
        db_dir=args.db_dir,
        collection_name=args.collection_name,
        embedding_model=args.embedding_model,
        openai_api_key=args.openai_api_key,
    )
    ui = build_ui(service)
    ui.queue().launch(server_name=args.server_host, server_port=args.server_port)


if __name__ == "__main__":
    main()


