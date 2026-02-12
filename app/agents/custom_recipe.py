import json
import os
from typing import List, Optional, Tuple, Any

import tiktoken
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from app.models.schemas import Ingredient, WeightField, RecipeGenerationOutput
from RAG.rag_system import get_vectordb_state
from logging_config import get_logger


logger = get_logger(__name__)


# Approximate USD prices per 1M tokens (update to match your account)
_RECIPE_MODEL_PRICING = {
    "gpt-4o-mini": {"input_per_million": 0.15, "output_per_million": 0.60},
    "gpt-4.1": {"input_per_million": 5.0, "output_per_million": 15.0},
    "gpt-4o": {"input_per_million": 5.0, "output_per_million": 15.0},
    "gpt-5": {"input_per_million": 5.0, "output_per_million": 15.0},
    "gpt-5-1": {"input_per_million": 5.0, "output_per_million": 15.0},
}


def _estimate_tokens(text: str, model_name: str) -> int:
    """Estimate token count for a given text and model."""
    base_model = model_name
    # tiktoken might not know about future models; map them to a close family
    if model_name in {"gpt-5", "gpt-5-1"}:
        base_model = "gpt-4o-mini"
    try:
        enc = tiktoken.encoding_for_model(base_model)
        return len(enc.encode(text))
    except Exception:
        # Fallback: rough heuristic 4 chars per token
        return max(1, len(text) // 4)


def _cost_for_recipe_model(model_name: str, input_tokens: int, output_tokens: int) -> float:
    """Compute approximate USD cost for recipe generation model."""
    pricing = _RECIPE_MODEL_PRICING.get(model_name)
    if not pricing:
        return 0.0
    in_price = pricing["input_per_million"]
    out_price = pricing["output_per_million"]
    input_cost = input_tokens / 1_000_000 * in_price
    output_cost = output_tokens / 1_000_000 * out_price
    return input_cost + output_cost


class RecipeGeneratorRequest(BaseModel):
    dish_name: str
    description: Optional[str] = None
    cuisine_type: Optional[str] = None
    serving_size: Optional[WeightField] = Field(default=WeightField(value=1, unit="per_serve"))
    ingredients: List[Ingredient]


class _RecipeLLMOutput(BaseModel):
    title: str = Field(description="Recipe title")
    servings: int = Field(description="Number of servings the recipe yields")
    time_total: Optional[str] = Field(
        default=None,
        description=(
            "Approximate total time period (NOT an exact duration). "
            "Use a range or an approximate phrase, e.g. '20–30 min', 'about 45 min', '1–1.5 hours'."
        ),
    )
    ingredients: List[str] = Field(description="Human-readable ingredient lines (include quantities and units)")
    steps: List[str] = Field(description="Step-by-step cooking instructions")
    notes: Optional[List[str]] = Field(default=None, description="Optional tips/notes")


_SYSTEM_PROMPT = """You are a professional chef and culinary technical writer.

Write a clear, realistic, and informative recipe that matches the dish name and cuisine style, using the provided ingredient list as the source of truth. explain just like a chef.

Rules:
- Use the provided ingredients, amounts, and units; do not introduce major new ingredients.
- Use reasonable quantities aligned with the provided ingredient amounts where possible.
- Produce concise, numbered steps with correct cooking order and food safety.
- Keep the recipe consistent with the requested portion size when given.
- For time, return an *approximate time period*, not an exact time. Use a range or an approximate phrase:
  - Good: "20–30 min", "about 45 min", "1–1.5 hours"
  - Bad: "23 minutes", "47 min 12 sec"
- Output must strictly match the structured schema.
"""


def _portion_desc(serving_size: Optional[WeightField]) -> str:
    if serving_size is None:
        return "per serve for one person"
    if serving_size.unit == "per_serve":
        return f"{serving_size.value} per_serve"
    return f"{serving_size.value} {serving_size.unit}"


def _flatten_ingredients_for_prompt(ingredients: List[Ingredient]) -> List[dict]:
    """
    Convert Ingredient objects into JSON-serializable dicts for prompting.
    Keep sub-ingredients if present (they can help recipe realism).
    """
    flat: List[dict] = []
    for ing in ingredients:
        item = ing.model_dump(mode="json")
        flat.append(item)
    return flat


def _format_recipe_text(model_out: _RecipeLLMOutput) -> str:
    lines: List[str] = []
    lines.append(model_out.title.strip())
    lines.append("")
    lines.append(f"Servings: {model_out.servings}")
    if model_out.time_total is not None and str(model_out.time_total).strip():
        lines.append(f"Total time: {str(model_out.time_total).strip()}")
    lines.append("")
    lines.append("Ingredients:")
    for ing_line in model_out.ingredients:
        ing_line = (ing_line or "").strip()
        if ing_line:
            lines.append(f"- {ing_line}")
    lines.append("")
    lines.append("Steps:")
    for i, step in enumerate(model_out.steps, start=1):
        step = (step or "").strip()
        if step:
            lines.append(f"{i}. {step}")
    if model_out.notes:
        notes = [n.strip() for n in model_out.notes if (n or "").strip()]
        if notes:
            lines.append("")
            lines.append("Notes:")
            for n in notes:
                lines.append(f"- {n}")
    return "\n".join(lines).strip() + "\n"


def recipe_generator(
    request: RecipeGeneratorRequest,
    model_name: str = "gpt5-low",
) -> Tuple[RecipeGenerationOutput, float]:
    """
    Checks if the query exists in cached data in redis.
    If it does, it returns the cached data.
    If it does not, it generates a recipe from the provided dish metadata + extracted ingredients.
    It then caches the data in redis.
    It then returns the recipe output and the cost of the model.
    """
    state = get_vectordb_state()
    redis_client_recipe = state["redis_client_recipe"]

    request_payload = request.model_dump(mode="json")
    cache_key = json.dumps(request_payload, sort_keys=True, ensure_ascii=False)
    stored_state = redis_client_recipe.hgetall(cache_key)
    if stored_state:
        result_raw = stored_state.get("result")
        cost_raw = stored_state.get("cost_usd")
        if isinstance(result_raw, bytes):
            result_raw = result_raw.decode("utf-8")
        if isinstance(cost_raw, bytes):
            cost_raw = cost_raw.decode("utf-8")
        if result_raw and cost_raw:
            result = RecipeGenerationOutput.model_validate_json(result_raw)
            cached_cost = float(cost_raw)
            logger.info(
                f"[CACHE] RecipeGenerator cache hit for dish={request.dish_name} model={model_name}"
            )
            return result, cached_cost

    # Cache miss: fall through to live recipe generation
    openai_api_key = os.getenv("OPENAI_API_KEY")

    # Dynamic router model instantiation logic (kept consistent with ingredient extractor)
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

    _llm_kwargs: dict[str, Any] = {
        "model": chosen_model,
        "temperature": 0,
        "top_p": 1,
        "api_key": openai_api_key,
    }
    if chosen_model in ["gpt-5", "gpt-5-1"]:
        _llm_kwargs["reasoning"] = {"effort": "low"}

    model = ChatOpenAI(**_llm_kwargs)
    structured_llm = model.with_structured_output(_RecipeLLMOutput)

    portion_desc = _portion_desc(request.serving_size)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", _SYSTEM_PROMPT),
            (
                "human",
                """Dish name: {dish_name}
                Cuisine type: {cuisine_type}
                Description: {description}
                Requested portion size: {portion_desc}

                Extracted ingredients (JSON):
                {ingredients_json}
                """,
                            ),
                        ]
                    )

    ingredients_json = json.dumps(
        _flatten_ingredients_for_prompt(request.ingredients),
        ensure_ascii=False,
        indent=2,
    )
    messages = prompt.format_messages(
        dish_name=request.dish_name,
        cuisine_type=request.cuisine_type or "N/A",
        description=request.description or "N/A",
        portion_desc=portion_desc,
        ingredients_json=ingredients_json,
    )

    # Estimate input tokens
    input_text_for_estimate = _SYSTEM_PROMPT + "\n\n" + str(messages[-1].content)
    input_tokens = _estimate_tokens(input_text_for_estimate, chosen_model)

    # Invoke the model
    llm_result: _RecipeLLMOutput = structured_llm.invoke(messages)

    # Estimate output tokens based on the structured result JSON
    try:
        llm_result_json = llm_result.model_dump_json()
    except Exception:
        llm_result_json = ""
    output_tokens = _estimate_tokens(llm_result_json, chosen_model)

    cost_usd = _cost_for_recipe_model(chosen_model, input_tokens, output_tokens)
    logger.info(
        f"[COST] RecipeGenerator model={chosen_model} "
        f"input_tokens={input_tokens} output_tokens={output_tokens} "
        f"cost_usd={cost_usd:.6f}"
    )

    # Post-process into final API output
    recipe_text = _format_recipe_text(llm_result)
    output = RecipeGenerationOutput(
        dish_name=request.dish_name,
        description=request.description,
        cuisine_type=request.cuisine_type,
        ingredients=request.ingredients,
        recipe=recipe_text,
    )

    # Cache final output
    output_json = output.model_dump_json()
    cached_results = {"result": output_json, "cost_usd": str(cost_usd)}
    redis_client_recipe.hmset(cache_key, cached_results)

    return output, cost_usd


