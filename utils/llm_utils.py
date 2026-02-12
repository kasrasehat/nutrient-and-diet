import json
import os
import zlib
from typing import Any, Dict, Optional, Tuple, Type

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from pydantic import BaseModel
from app.models.schemas import IngredientNutrientRequestList
from logging_config import get_logger


logger = get_logger(__name__)


PROMPT_CACHE_RETENTION = os.getenv("OPENAI_PROMPT_CACHE_RETENTION", "24h")
PROMPT_CACHE_SHARDS = int(os.getenv("OPENAI_PROMPT_CACHE_SHARDS", "1") or 1)
PROMPT_VERSION = "v1"

_LLM_MODEL_PRICING = {
    "gpt-4o-mini": {"input_per_million": 0.15, "output_per_million": 0.60},
    "gpt-4.1": {"input_per_million": 5.0, "output_per_million": 15.0},
    "gpt-4o": {"input_per_million": 5.0, "output_per_million": 15.0},
    "gpt-5": {"input_per_million": 5.0, "output_per_million": 15.0},
    "gpt-5-1": {"input_per_million": 5.0, "output_per_million": 15.0},
    "gpt-5.1": {"input_per_million": 5.0, "output_per_million": 15.0},
}


def _estimate_tokens(text: str, model_name: str) -> int:
    """Estimate token count for a given text and model."""
    # tiktoken is optional in this repo; fall back to a heuristic if not installed.
    try:
        import tiktoken  # type: ignore

        base_model = model_name
        if model_name in {"gpt-5", "gpt-5-1", "gpt-5.1"}:
            base_model = "gpt-4o-mini"
        enc = tiktoken.encoding_for_model(base_model)
        return len(enc.encode(text))
    except Exception:
        return max(1, len(text) // 4)


def _cost_for_model_with_cached_input(
    model_name: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int,
) -> float:
    pricing = _LLM_MODEL_PRICING.get(model_name)
    if not pricing:
        return 0.0

    in_price = float(pricing["input_per_million"])
    out_price = float(pricing["output_per_million"])

    cached_multiplier = float(os.getenv("OPENAI_CACHED_INPUT_MULTIPLIER", "0.1") or 0.1)
    if cached_multiplier < 0:
        cached_multiplier = 0.0

    cached_tokens = max(0, int(cached_tokens or 0))
    prompt_tokens = max(0, int(prompt_tokens or 0))
    completion_tokens = max(0, int(completion_tokens or 0))

    non_cached_prompt_tokens = max(0, prompt_tokens - cached_tokens)

    input_cost = (non_cached_prompt_tokens / 1_000_000) * in_price
    cached_input_cost = (cached_tokens / 1_000_000) * in_price * cached_multiplier
    output_cost = (completion_tokens / 1_000_000) * out_price
    return float(input_cost + cached_input_cost + output_cost)


def _extract_usage_tokens(raw_msg: Any) -> Tuple[int, int, int]:
    """
    Best-effort extraction of (prompt_tokens, completion_tokens, cached_tokens)
    from LangChain's AIMessage.usage_metadata across providers/endpoints.
    """
    if raw_msg is None:
        return 0, 0, 0
    try:
        meta = raw_msg.usage_metadata
        input_tokens = meta["input_tokens"]
        output_tokens = meta["output_tokens"]
        cached_tokens = meta["input_token_details"]["cache_read"]
        return int(input_tokens or 0), int(output_tokens or 0), int(cached_tokens or 0)
    except Exception:
        return 0, 0, 0


def _stable_json_dumps(obj: dict) -> str:
    """Stable serialization to avoid accidental cache misses."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _crc32_u32(text: str) -> int:
    return zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF


def _build_prompt_cache_key(prefix_version: str, model: str, shard: int) -> str:
    return f"generic_prompt:{prefix_version}:model={model}:shard={shard}"


def invoke_llm(
    *,
    system_prompt: str,
    user_payload: Dict[str, Any],
    model_name: str,
    prompt_cache_retention: Optional[int] = None,
    output_schema: Optional[Type[BaseModel]] = None,
) -> Tuple[str, float]:
    """Invoke a chat model with a JSON user payload and optional prompt caching."""
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is not set in the environment.")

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

    if "prompt" in user_payload and isinstance(user_payload["prompt"], str):
        runtime_json = user_payload["prompt"]
    else:
        runtime_json = _stable_json_dumps(user_payload)
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=runtime_json),
    ]

    retention = PROMPT_CACHE_RETENTION if prompt_cache_retention is None else prompt_cache_retention
    use_retention = retention not in (None, 0, "0", "0h", "0s", "none", "None")
    supports_prompt_cache = chosen_model != "gpt-4o-mini"
    if not supports_prompt_cache:
        use_retention = False
    shard = 0
    if use_retention and PROMPT_CACHE_SHARDS > 1:
        shard = _crc32_u32(runtime_json) % PROMPT_CACHE_SHARDS

    prompt_cache_key = _build_prompt_cache_key(
        prefix_version=PROMPT_VERSION,
        model=chosen_model,
        shard=shard,
    )

    llm_kwargs: Dict[str, Any] = {
        "model": chosen_model,
        "temperature": 0,
        "top_p": 1,
        "api_key": openai_api_key,
        "use_responses_api": True,
        "request_timeout": 60,
        "max_retries": 2,
    }

    if use_retention:
        llm_kwargs["prompt_cache_retention"] = retention

    if chosen_model in ["gpt-5", "gpt-5-1"]:
        llm_kwargs["reasoning"] = {"effort": "low"}

    model = ChatOpenAI(**llm_kwargs)
    schema = output_schema or IngredientNutrientRequestList
    structured_llm = model.with_structured_output(schema, include_raw=True)

    if use_retention:
        response = structured_llm.invoke(
            messages,
            prompt_cache_key=prompt_cache_key,
            prompt_cache_retention=retention,
        )
    else:
        response = structured_llm.invoke(messages)

    parsing_error = response.get("parsing_error") if isinstance(response, dict) else None
    if parsing_error:
        raise parsing_error

    raw_msg = response.get("raw") if isinstance(response, dict) else None

    if isinstance(response, dict) and "parsed" in response:
        parsed = response["parsed"]
        try:
            result_json = parsed.model_dump_json()
        except Exception:
            result_json = json.dumps(parsed.model_dump())

        # Cost: mirror custom_ingred_find.py (prefer usage_metadata, fallback to estimation)
        prompt_tokens, completion_tokens, cached_tokens = _extract_usage_tokens(raw_msg)
        output_tokens = completion_tokens or _estimate_tokens(result_json, chosen_model)
        input_tokens = prompt_tokens or _estimate_tokens(system_prompt + "\n" + runtime_json, chosen_model)
        cost_usd = _cost_for_model_with_cached_input(chosen_model, input_tokens, output_tokens, cached_tokens)
        logger.info(
            f"[COST]food_decomposer_llm LLM model={chosen_model} "
            f"input_tokens~={input_tokens} output_tokens~={output_tokens} "
            f"cached_tokens={cached_tokens} prompt_cache_key={prompt_cache_key} "
            f"cost_usd~={cost_usd:.6f}"
        )
        return result_json, float(cost_usd)

    if isinstance(response, IngredientNutrientRequestList):
        try:
            result_json = response.model_dump_json()
        except Exception:
            result_json = json.dumps(response.model_dump())

        # Without raw usage, we can only estimate.
        output_tokens = _estimate_tokens(result_json, chosen_model)
        input_tokens = _estimate_tokens(system_prompt + "\n" + runtime_json, chosen_model)
        cost_usd = _cost_for_model_with_cached_input(chosen_model, input_tokens, output_tokens, 0)
        logger.info(
            f"[COST]food_decomposer_llm LLM model={chosen_model} "
            f"input_tokens~={input_tokens} output_tokens~={output_tokens} "
            f"cached_tokens=0 prompt_cache_key={prompt_cache_key} "
            f"cost_usd~={cost_usd:.6f}"
        )
        return result_json, float(cost_usd)

    content = getattr(response, "content", "") or ""
    output_tokens = _estimate_tokens(content, chosen_model)
    input_tokens = _estimate_tokens(system_prompt + "\n" + runtime_json, chosen_model)
    cost_usd = _cost_for_model_with_cached_input(chosen_model, input_tokens, output_tokens, 0)
    logger.info(
        f"[COST]food_decomposer_llm LLM model={chosen_model} "
        f"input_tokens~={input_tokens} output_tokens~={output_tokens} "
        f"cached_tokens=0 prompt_cache_key={prompt_cache_key} "
        f"cost_usd~={cost_usd:.6f}"
    )
    return content, float(cost_usd)
