from fastapi import FastAPI, HTTPException, UploadFile, File
from contextlib import asynccontextmanager
from fastapi.responses import JSONResponse, RedirectResponse, Response
import openai
import asyncio
import os
import redis
from openai import OpenAI
from agents import Agent, Runner, Handoff, Tool
from agents.usage import Usage
from agents.items import ModelResponse
from typing import Dict, List, Any, Optional
from difflib import SequenceMatcher
from logging_config import get_logger, LOG_DIR, _write_run_log
from app.models.schemas import (
    IngredientExtractionInput,
    IngredientExtractionOutput,
    Ingredient,
    SubIngredient,
    SubIngredient_with_ID,
    NutrientField,
    NutrientOutput,
    NutrientCalculationInput,
    IngredientsNutrientInput,
    Ingredient_with_id,
    IngredientExtractionOutputWithId,
    ExtractAndLabelAndCalculateNutrientWithId,
    IngredientNutrientRequest,
    FoodLabelingInput,
    AllergenLabelingOutput,
    DietLabelingOutput,
    ExtractAndCalculateNutrient,
    ExtractAndLabel,
    ExtractAndLabelAndCalculateNutrient,
    SearchFoodRequest,
    SearchFoodResponse,
    ConversionFactorsRequest,
    ConversionFactorsResponse,
    FoodSearchResult,
    output_serving_size,
    Ingredient_extractor_service_output,
    NutrientCalculationServiceOutput,
    RecipeGenerationInput,
    RecipeGenerationServiceOutput,
    DemoIngredientNutrientRequestList,
    FoodInput,
)
from app.agents.ingredient_agent import agent, decomposer
from app.agents.nutrient_calc import nutrient_calc_agent
from app.agents.labeling_agent import allergen_labeling_agent, diet_labeling_agent
from app.agents.custom_allergen_find import _sanitize_allergen_id
from app.agents.custom_allergen_labeling import detect_allergens_llm
from app.agents.custom_nutrient_calc import (
    calculate_dish_nutrients,
    _round_nutrient_value,
    _apply_rounding_rules_to_output,
)
from app.agents.custom_ingred_find import extract_ingredients_direct, find_weight_per_serve
from app.agents.custom_diet_labeling import detect_diets
from app.agents.custom_food_decomposer import food_decomposer
from app.agents.custom_recipe import recipe_generator, RecipeGeneratorRequest
from preprocessing.main import preprocess_food
from RAG.rag_system import get_rag_cost_summary, try_extract_single_ingredient_from_dataset
from RAG.rag_portion import get_conversion_factors_for_query_with_match
import json
import uvicorn
from RAG.rag_system import get_vectordb_state
# from utils.process_products_csv import process_csv as process_products_csv_file
import tempfile
from pathlib import Path

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
from agents import set_tracing_export_api_key
from utils import StepTimer, CostAccumulator

logger = get_logger(__name__)

set_tracing_export_api_key(OPENAI_API_KEY)


def _string_similarity(a: str, b: str) -> float:
    """
    Compute a simple similarity ratio between two strings using SequenceMatcher.
    """
    return SequenceMatcher(None, a, b).ratio()


def _sanitize_name(name: str) -> str:
    """Sanitize ingredient/sub-ingredient name using the allergen sanitizer."""
    sanitized = _sanitize_allergen_id(name or "")
    return (sanitized.replace("_", " ").strip()) or (name or "")


def _validate_serving_size(serving_size: Any) -> None:
    """
    Validate serving size payload across all services.

    Requirement:
      - If serving_size.value <= 0, return error message: "value should be over than 0"
    """
    if serving_size is None:
        return
    value = getattr(serving_size, "value", None)
    # In case a request type doesn't have a numeric value, don't block it here.
    if value is None:
        raise HTTPException(status_code=400, detail="value should be determined")
    try:
        if float(value) <= 0:
            raise HTTPException(status_code=400, detail="value should be over than 0")
    except (TypeError, ValueError):
        # If value is not numeric, treat it as invalid.
        raise HTTPException(status_code=400, detail="value should be over than 0")


def _transform_standard_food_ingredients(ingredients: List[Ingredient]) -> List[Ingredient]:
    """
    If there's exactly 1 ingredient with sub_ingredients, it means the LLM recognized
    this as a standard food. In that case, transform the sub_ingredients into the main
    ingredients list and sanitize names.
    """
    if len(ingredients) == 1 and ingredients[0].sub_ingredients:
        # This is a standard food - promote sub_ingredients to main ingredients
        new_ingredients = []
        for sub_ing in ingredients[0].sub_ingredients:
            new_ing = Ingredient(
                name=_sanitize_name(sub_ing.name),
                amount=sub_ing.amount,
                unit=sub_ing.unit,
                cook_method=sub_ing.cook_method,
                sub_ingredients=None  # Clear sub_ingredients since we're promoting them
            )
            new_ingredients.append(new_ing)
        return new_ingredients
    else:
        # Not a standard food or no sub_ingredients - sanitize existing names
        sanitized_ingredients = []
        for ing in ingredients:
            sanitized_ing = Ingredient(
                name=_sanitize_name(ing.name),
                amount=ing.amount,
                unit=ing.unit,
                cook_method=ing.cook_method,
                sub_ingredients=ing.sub_ingredients
            )
            # Also sanitize sub_ingredient names if they exist
            if sanitized_ing.sub_ingredients:
                sanitized_subs = []
                for sub in sanitized_ing.sub_ingredients:
                    sanitized_sub = SubIngredient(
                        name=_sanitize_name(sub.name),
                        amount=sub.amount,
                        unit=sub.unit,
                        cook_method=sub.cook_method
                    )
                    sanitized_subs.append(sanitized_sub)
                sanitized_ing.sub_ingredients = sanitized_subs
            sanitized_ingredients.append(sanitized_ing)
        return sanitized_ingredients


def _get_ingredient_names_for_allergen_detection(ingredients: List[Ingredient]) -> List[str]:
    """
    Get ingredient names for allergen detection.
    If any ingredient has sub_ingredients, send only the sub_ingredients' names.
    Otherwise, send ingredient names + sub_ingredient names.
    """
    if not ingredients:
        return []

    names = []

    # Check if any ingredient has sub_ingredients
    has_any_sub_ingredients = any(ing.sub_ingredients for ing in ingredients)

    if has_any_sub_ingredients:
        # Send only sub_ingredients' names
        for ing in ingredients:
            if ing.sub_ingredients:
                for sub in ing.sub_ingredients:
                    if sub.name and str(sub.name).strip():
                        names.append(_sanitize_name(str(sub.name)))
                        
            else:
                if ing.name and str(ing.name).strip():
                    names.append(_sanitize_name(str(ing.name)))
    else:
        # Send ingredient names + sub_ingredient names
        for ing in ingredients:
            if ing.name and str(ing.name).strip():
                names.append(_sanitize_name(str(ing.name)))
            if ing.sub_ingredients:
                for sub in ing.sub_ingredients:
                    if sub.name and str(sub.name).strip():
                        names.append(_sanitize_name(str(sub.name)))

    return names

# # -------- Cost computation helpers --------

# # USD prices per 1M tokens (approximate; update to match your account)
# MODEL_PRICING: Dict[str, Dict[str, float]] = {
#     # All agents in this app are configured to use gpt-4.1
#     "gpt-4.1": {
#         "input_per_million": 5.0,   # $5.00 / 1M input tokens
#         "output_per_million": 15.0, # $15.00 / 1M output tokens
#     },
# }


# def _sum_usage(responses: List[ModelResponse]) -> Usage:
#     """Aggregate token usage across all model responses from an agent run."""
#     total = Usage()
#     for r in responses:
#         total.add(r.usage)
#     return total


# def _cost_for_model(model_name: Any, usage: Usage) -> Dict[str, Any]:
#     """
#     Compute USD cost for a given model + Usage.
#     Returns a dict with model, token counts, and cost breakdown.
#     """
#     model_name_str = str(model_name)
#     pricing = MODEL_PRICING.get(model_name_str)
#     data: Dict[str, Any] = {
#         "model": model_name_str,
#         "input_tokens": usage.input_tokens,
#         "output_tokens": usage.output_tokens,
#         "input_cost": None,
#         "output_cost": None,
#         "total_cost": None,
#     }
#     if not pricing:
#         return data

#     in_price = pricing["input_per_million"]
#     out_price = pricing["output_per_million"]

#     input_cost = usage.input_tokens / 1_000_000 * in_price
#     output_cost = usage.output_tokens / 1_000_000 * out_price

#     data["input_cost"] = input_cost
#     data["output_cost"] = output_cost
#     data["total_cost"] = input_cost + output_cost
#     return data

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle application startup and shutdown events."""
    # Startup
    try:
        from RAG.rag_system import get_vectordb_state
        logger.info("Pre-loading vector databases...")
        state = get_vectordb_state()
        logger.info(f"Successfully loaded vector databases: {list(state.keys())}")
    except Exception as e:
        logger.warning(f"Failed to pre-load vector databases: {e}")
        # Don't fail the startup if vector DB loading fails

    yield

    # Shutdown (if needed in the future)
    pass

app = FastAPI(title="IntRest AI Microservice", lifespan=lifespan)

async def decompose_composite_ingredients(extracted: IngredientExtractionOutput) -> IngredientExtractionOutput:
    simple_ingredients = []
    composite_ingredients = []

    # Detect composite ingredients
    for ing in extracted.ingredients:
        if ing.sub_ingredients == []:
            composite_ingredients.append(ing)
        else:
            simple_ingredients.append(ing)

    # If no decomposition is needed
    if not composite_ingredients:
        return extracted

    try:
        # Build input for decomposer agent
        decomposer_input = {
            "dish_name": extracted.dish_name,
            "ingredients": [
                ing.model_dump(exclude={"sub_ingredients"}) for ing in composite_ingredients
            ]
        }

        result = await Runner.run(
            decomposer,
            input=json.dumps(decomposer_input)
        )

        decomposed = IngredientExtractionOutput.model_validate(result.final_output)

        # Combine decomposed + original simple ingredients
        return IngredientExtractionOutput(
            dish_name=extracted.dish_name,
            ingredients=simple_ingredients + decomposed.ingredients
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Decomposer failed: {str(e)}")


def _merge_nutrients(outputs: List[NutrientOutput], dish_name: str) -> NutrientOutput:
    totals: Dict[tuple[str, str], NutrientField] = {}
    order: List[tuple[str, str]] = []
    for output in outputs:
        for nf in output.nutrients:
            key = (str(nf.nutrientName).strip().lower(), str(nf.unit))
            if key not in totals:
                totals[key] = NutrientField(
                    nutrientName=nf.nutrientName,
                    value=float(nf.value),
                    unit=nf.unit,
                    source=nf.source,
                )
                order.append(key)
            else:
                totals[key].value = float(totals[key].value) + float(nf.value)

    merged = []
    for key in order:
        nf = totals[key]
        nf.value = _round_nutrient_value(nf.nutrientName, nf.unit, nf.value)
        merged.append(nf)
    return NutrientOutput(dish_name=dish_name, nutrients=merged)


def _combine_serving_sizes(
    results: List[ExtractAndLabelAndCalculateNutrient],
    fallback: Optional[output_serving_size],
) -> output_serving_size:
    units = [res.serving_size.unit for res in results if res.serving_size]
    values = [res.serving_size.value for res in results if res.serving_size]
    if units and all(u == units[0] or u in ["g", "ml"] for u in units):
        total_value = round(sum(float(v) for v in values), 1)
        return output_serving_size(value=total_value, unit=units[0])
    if fallback is not None:
        return fallback
    if results:
        return results[0].serving_size
    return output_serving_size(value=0.0, unit="g")


def _combine_combo_results(
    request: IngredientNutrientRequest,
    results: List[ExtractAndLabelAndCalculateNutrient],
) -> ExtractAndLabelAndCalculateNutrient:
    
    combined_ingredients: List[Ingredient] = []
    if len(results) == 1:
        return results[0]
    
    # Main dish is always the first item; all other dishes become composite ingredients
    # whose sub_ingredients are that dish's ingredients.
    main_res = results[0]
    main_dish_name = main_res.ingredients.dish_name

    # Start with main dish's own ingredients
    combined_ingredients.extend(main_res.ingredients.ingredients)

    def _subingredients_from_dish(res: ExtractAndLabelAndCalculateNutrient) -> List[SubIngredient]:
        subs: List[SubIngredient] = []
        for ing in (res.ingredients.ingredients or []):
            if ing.sub_ingredients:
                # Flatten one level: keep the already-extracted sub_ingredients (most detailed).
                subs.extend(list(ing.sub_ingredients))
            else:
                # Fall back to a single sub-ingredient line.
                subs.append(
                    SubIngredient(
                        name=ing.name,
                        amount=float(ing.amount or 0.0),
                        unit=ing.unit or "g",
                        cook_method=ing.cook_method,
                    )
                )
        return subs

    def _rollup_amount_unit(subs: List[SubIngredient]) -> tuple[Optional[float], Optional[Any]]:
        if not subs:
            return None, None
        units = [s.unit for s in subs if getattr(s, "unit", None)]
        # if units and all(u == units[0] for u in units):
        if units:
            total = sum(float(s.amount or 0.0) for s in subs)
            return round(total, 1), units[0]
        return None, None

    # Add each additional dish as a composite ingredient in the main dish.
    for res in results[1:]:
        subs = _subingredients_from_dish(res)
        amt, unit = _rollup_amount_unit(subs)
        combined_ingredients.append(
            Ingredient(
                name=res.ingredients.dish_name,
                amount=amt,
                unit=unit,
                cook_method=None,
                sub_ingredients=subs or None,
            )
        )

    allergens: set[str] = set()
    diets: Optional[set[str]] = None
    nutrient_outputs: List[NutrientOutput] = []
    total_burning_rate = 0.0

    for res in results:
        nutrient_outputs.append(res.nutrients)
        total_burning_rate += float(res.burning_rate or 0.0)
        allergens.update(res.allergen_labels.allergen_labels or [])
        diet_set = set(res.diet_labels.diet_labels or [])
        diets = diet_set if diets is None else diets.intersection(diet_set)

    if diets is None:
        diets = set()

    fallback_serving_size = None
    if request.serving_size and request.serving_size.unit in ("g", "ml"):
        fallback_serving_size = output_serving_size(
            value=request.serving_size.value,
            unit=request.serving_size.unit,
        )

    serving_size = _combine_serving_sizes(results, fallback_serving_size)

    combined_output = IngredientExtractionOutput(
        dish_name=main_dish_name,
        ingredients=combined_ingredients,
        description=request.description,
        cuisine_type=request.cuisine_type,
    )

    combined_nutrients = _merge_nutrients(nutrient_outputs, request.dish_name)
    combined_allergens = AllergenLabelingOutput(allergen_labels=sorted(allergens))
    combined_diets = DietLabelingOutput(diet_labels=sorted(diets))
    _apply_rounding_rules_to_output(combined_nutrients, combined_output.ingredients)

    return ExtractAndLabelAndCalculateNutrient(
        ingredients=combined_output,
        allergen_labels=combined_allergens,
        diet_labels=combined_diets,
        nutrients=combined_nutrients,
        burning_rate=round(total_burning_rate),
        serving_size=serving_size,
    )


async def _run_full_pipeline_for_request(
    request: IngredientNutrientRequest,
    timer: StepTimer,
    cost_acc: CostAccumulator,
    *,
    include_rag_cost: bool = True,
) -> ExtractAndLabelAndCalculateNutrient:
    _validate_serving_size(request.serving_size)
    logger.info(
        "[PIPELINE] Starting full pipeline for dish=%r source=%r description=%r cuisine=%r",
        request.dish_name,
        request.source,
        request.description,
        request.cuisine_type,
    )

    branded = False
    standard_serving_size = None
    standard_serving_size_unit = None

    state = get_vectordb_state()
    redis_client_total = state["redis_client_total"]

    # Exclude weight so that different requested portion sizes
    # for the same dish share the same cached base result.
    request_payload = request.model_dump(exclude={"serving_size"})
    cache_key = json.dumps(request_payload, sort_keys=True)
    stored_state = redis_client_total.hgetall(cache_key)

    if stored_state:
        # Retrieve and parse branded metadata
        branded_raw = stored_state.get("branded")
        branded = (branded_raw == "1")
        
        standard_serving_size_raw = stored_state.get("standard_serving_size")
        try:
            standard_serving_size = float(standard_serving_size_raw)
        except (ValueError, TypeError):
            standard_serving_size = 100.0
        
        standard_serving_size_unit = stored_state.get("standard_serving_size_unit")

        cost_usd = 0.0
        # Determine scaling factor and serving size from request
        if request.serving_size.unit in ("g", "ml"):
            inv_weight_factor = request.serving_size.value / 100
            w = request.serving_size.value
            serving_size = output_serving_size(value=w, unit=request.serving_size.unit)
        elif request.serving_size.unit == "per_serve":
            if branded:
                inv_weight_factor = standard_serving_size / 100
                serving_size = output_serving_size(value=standard_serving_size, unit=standard_serving_size_unit)
            else:
                with timer.step("find_weight_per_serve"):
                    w, unit, cost_usd = find_weight_per_serve(request.dish_name, model_name="gpt5-low")
                cost_acc.add("find_weight_per_serve", cost_usd, model="gpt5-low")
                inv_weight_factor = w / 100
                serving_size = output_serving_size(value=w, unit=unit)
        else:
            if branded:
                inv_weight_factor = standard_serving_size / 100
                serving_size = output_serving_size(value=standard_serving_size, unit=standard_serving_size_unit)
            else:
                with timer.step("find_weight_per_serve"):
                    w, unit, cost_usd = find_weight_per_serve(request.dish_name, model_name="gpt5-low")
                cost_acc.add("find_weight_per_serve", cost_usd, model="gpt5-low")
                inv_weight_factor = w / 100
                serving_size = output_serving_size(value=w, unit=unit)

        ingredients_raw = stored_state.get("ingredients")
        cost_raw = stored_state.get("total_cost_usd")
        nutrients_raw = stored_state.get("nutrients for 100g")
        burning_rate_raw = stored_state.get("burning_rate")
        allergens_raw = stored_state.get("allergen_labels")
        diet_raw = stored_state.get("diet_labels")

        if (
            ingredients_raw
            and cost_raw
            and nutrients_raw
            and burning_rate_raw
            and allergens_raw
            and diet_raw
        ):
            extracted = IngredientExtractionOutput.model_validate_json(ingredients_raw)
            nutrients = NutrientOutput.model_validate_json(nutrients_raw)
            ingred_cost_usd = float(cost_raw)
            burning_rate = float(burning_rate_raw)

            # Apply standard food transformation if needed
            transformed_ingredients = _transform_standard_food_ingredients(extracted.ingredients)
            extracted.ingredients = transformed_ingredients

            allergen_list = json.loads(allergens_raw)
            allergen_output = AllergenLabelingOutput(allergen_labels=allergen_list)

            diet_dict = json.loads(diet_raw)
            diet_output = DietLabelingOutput.model_validate(diet_dict)

            # Scale ingredients and nutrients back to requested amount.
            for ing in extracted.ingredients:
                ing.amount = (ing.amount or 0.0) * inv_weight_factor
                if ing.sub_ingredients:
                    for sub_ing in ing.sub_ingredients:
                        sub_ing.amount = (sub_ing.amount or 0.0) * inv_weight_factor

            for nutrient in nutrients.nutrients:
                nutrient.value = (nutrient.value or 0.0) * inv_weight_factor

            _apply_rounding_rules_to_output(nutrients, extracted.ingredients)

            burning_rate = round(burning_rate * inv_weight_factor)
            total_cost_usd = ingred_cost_usd + cost_usd
            cost_acc.add("cache_total_cost_usd", total_cost_usd, model="cache")

            logger.info(
                "[CACHE] /extract-ingredients-label-and-calculate-nutrients HIT "
                f"dish={extracted.dish_name!r} total_cost_usd={total_cost_usd:.6f}"
            )
            logger.info("****************************************************************************************************")
            logger.info("****************************************************************************************************")

            return ExtractAndLabelAndCalculateNutrient(
                ingredients=extracted,
                allergen_labels=allergen_output,
                diet_labels=diet_output,
                nutrients=nutrients,
                burning_rate=burning_rate,
                serving_size=serving_size,
            )

    # ---- CACHE MISS: run full pipeline ----
    # 1) Ingredient extraction
    # Step 1: Ingredient extraction with dataset single-ingredient shortcut (fast path)
    with timer.step("try_single_ingredient_from_dataset"):
        shortcut = try_extract_single_ingredient_from_dataset(request)

    if shortcut is not None:
        nut_extracted, ingred_cost_usd, metadata, standard_serving_size, standard_serving_size_unit = shortcut
        cost_acc.add("try_single_ingredient_from_dataset", float(ingred_cost_usd or 0.0), model="dataset_match")
        if not metadata:
            with timer.step("extract_ingredients_direct"):
                extracted, ingred_cost_usd = extract_ingredients_direct(
                    request, model_name="gpt-5.1"
                )   
            cost_acc.add("extract_ingredients_direct", ingred_cost_usd, model="gpt-5.1")
            total_amount = sum([ing.amount for ing in extracted.ingredients])
            nut_extracted.ingredients[0].amount = total_amount
        else:
            branded = True
            nutrients, burning_rate = metadata
             # metadata is (NutrientOutput, burning_rate) from branded food logic
            extracted = nut_extracted.model_copy(deep=True) # The shortcut already provided the structured ingredients
            # Serving size is implicitly handled because branded food extraction 
            # matches the CSV serving size. We rely on the standard logic below 
            # to scale from total_amount -> 100g -> requested serve.

    else:
        # Step 1b: Ingredient extraction with custom direct model
        with timer.step("extract_ingredients_direct"):
            extracted, ingred_cost_usd = extract_ingredients_direct(
                request, model_name="gpt-5.1"
            )

        nut_extracted = extracted.model_copy(deep=True)
        cost_acc.add("extract_ingredients_direct", ingred_cost_usd, model="gpt-5.1")

    if extracted.ingredients:
        total_amount = sum([ing.amount for ing in extracted.ingredients])
        if branded:
            serving_size =  output_serving_size(value=total_amount, unit=standard_serving_size_unit)
        else:
            
            if request.serving_size.unit == "g" or request.serving_size.unit == "ml":
                serving_size = output_serving_size(value=total_amount, unit=request.serving_size.unit)
            elif request.serving_size.unit == "per_serve":
                serving_size = output_serving_size(value=total_amount, unit="g")
            else:
                serving_size = output_serving_size(value=total_amount, unit="g")

        weight_factor = 100/total_amount
        inv_weight_factor = 1/weight_factor

        for ing in extracted.ingredients:
            ing.amount = round(ing.amount * weight_factor, 2)

            if ing.sub_ingredients:
                for sub_ing in ing.sub_ingredients:
                    sub_ing.amount = round(sub_ing.amount * weight_factor, 2)

        for ing in nut_extracted.ingredients:
                ing.amount = round(ing.amount * weight_factor, 2)
                
                if ing.sub_ingredients:
                    for sub_ing in ing.sub_ingredients:
                        sub_ing.amount = round(sub_ing.amount * weight_factor, 2)

    # 2) Nutrient calculation
    if branded:
        nuts, burns = metadata
        for nutrient in nuts.nutrients:
            nutrient.value = round(nutrient.value , 3)

        nutrients, burning_rate = nuts, burns
    else:
        with timer.step("calculate_dish_nutrients"):
            nutrients, burning_rate = calculate_dish_nutrients(
                nut_extracted.dish_name, nut_extracted.ingredients
            )

    # 3) Rule-based allergen detection
    ingredient_names = _get_ingredient_names_for_allergen_detection(extracted.ingredients)

    if ingredient_names:
        with timer.step("detect_allergens_llm"):
            allergen_detection, allergen_cost_usd = await detect_allergens_llm(
                dish_name=extracted.dish_name,
                ingredients=ingredient_names,
            )
        cost_acc.add("detect_allergens_llm", allergen_cost_usd, model="allergen_labeling")
        allergen_labels = allergen_detection.get("allergens", [])
    else:
        allergen_labels = []

    # 4) Diet labeling via cached detector
    with timer.step("detect_diets"):
        diet_output, diet_cost_usd = await detect_diets(
            FoodLabelingInput(
                dish_name=extracted.dish_name,
                ingredients=extracted.ingredients,
            )
        )
    cost_acc.add("detect_diets", diet_cost_usd, model="diet_labeling")

    # ---- COST COMPUTATION (ingredients + diet + RAG) ----
    total_agent_cost = float(ingred_cost_usd or 0.0) + float(diet_cost_usd or 0.0) + float(allergen_cost_usd or 0.0)

    rag_cost = {"rag_total_cost_usd": 0.0}
    rag_total = 0.0
    if include_rag_cost:
        rag_cost = get_rag_cost_summary(reset=True)
        rag_total = float(rag_cost.get("rag_total_cost_usd", 0.0) or 0.0)
        cost_acc.add("rag_total_cost_usd", rag_total, model="rag")
    total_cost_usd = total_agent_cost + rag_total

    # Apply standard food transformation if needed (before caching)
    transformed_ingredients = _transform_standard_food_ingredients(extracted.ingredients)
    transformed_output = IngredientExtractionOutput(
        dish_name=extracted.dish_name,
        ingredients=transformed_ingredients,
        description=extracted.description,
        cuisine_type=extracted.cuisine_type
    )

    logger.info(
        "[COST] Full pipeline /extract-ingredients-label-and-calculate-nutrients "
        f"dish={transformed_output.dish_name!r} "
        f"ingredient_model_cost_usd={float(ingred_cost_usd or 0.0):.6f} "
        f"diet_model_cost_usd={float(diet_cost_usd or 0.0):.6f} "
        f"rag_cost={rag_cost} "
        f"TOTAL={total_cost_usd:.6f} USD"
    )

    # Cache results per 100 g of dish
    try:
        cached_results = {
            "ingredients": json.dumps(transformed_output.model_dump()),
            "total_cost_usd": str(total_cost_usd),
            "nutrients for 100g": json.dumps(nutrients.model_dump()),
            "burning_rate": str(burning_rate),
            "allergen_labels": json.dumps(allergen_labels),
            "diet_labels": json.dumps(diet_output.model_dump()),
            "standard_serving_size": str(standard_serving_size) if standard_serving_size is not None else "",
            "standard_serving_size_unit": standard_serving_size_unit or "",
            "branded": "1" if branded else "0",
        }
        redis_client_total.hmset(cache_key, cached_results)
    except Exception as e:
        logger.warning(f"Redis hmset failed in full pipeline cache: {e}")

    # Use transformed ingredients for the final response
    extracted = transformed_output

    # Scale to requested serve
    for ing in extracted.ingredients:
        ing.amount = (ing.amount or 0.0) * inv_weight_factor
        if ing.sub_ingredients:
            for sub_ing in ing.sub_ingredients:
                sub_ing.amount = (sub_ing.amount or 0.0) * inv_weight_factor

    for nutrient in nutrients.nutrients:
        nutrient.value = (nutrient.value or 0.0) * inv_weight_factor

    _apply_rounding_rules_to_output(nutrients, extracted.ingredients)

    burning_rate = round(burning_rate * inv_weight_factor)

    return ExtractAndLabelAndCalculateNutrient(
        ingredients=extracted,
        allergen_labels=AllergenLabelingOutput(allergen_labels=allergen_labels),
        diet_labels=diet_output,
        nutrients=nutrients,
        burning_rate=burning_rate,
        serving_size=serving_size,
    )


# Route to redirect root to API documentation
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")
    

@app.post("/extract-ingredients", response_model=Ingredient_extractor_service_output)
async def extract_and_clean_ingredients(input_data: IngredientExtractionInput):
    timer = StepTimer()
    cost_acc = CostAccumulator()
    try:
        _validate_serving_size(input_data.serving_size)
        # Step 1: Ingredient extraction with custom direct model
        with timer.step("extract_ingredients_direct"):
            extracted, ingred_cost_usd = extract_ingredients_direct(
                input_data, model_name="gpt-5.1"
            )
        cost_acc.add("extract_ingredients_direct", ingred_cost_usd, model="gpt-5.1")
        
        if extracted.ingredients:
            total_amount = sum([ing.amount for ing in extracted.ingredients])
            if input_data.serving_size.unit == "g" or input_data.serving_size.unit == "ml":
                serving_size = output_serving_size(value=total_amount, unit=input_data.serving_size.unit)
            elif input_data.serving_size.unit == "per_serve":
                serving_size = output_serving_size(value=total_amount, unit="g")

        # Apply standard food transformation if needed
        transformed_ingredients = _transform_standard_food_ingredients(extracted.ingredients)
        transformed_output = IngredientExtractionOutput(
            dish_name=extracted.dish_name,
            ingredients=transformed_ingredients,
            description=extracted.description,
            cuisine_type=extracted.cuisine_type
        )

        return Ingredient_extractor_service_output(
            ingredients=transformed_output,
            serving_size=serving_size
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Extraction or decomposition failed: {str(e)}")
    finally:
        _write_run_log(timer, cost_acc, LOG_DIR)


@app.post("/preprocess-food", response_model=DemoIngredientNutrientRequestList)
def preprocess_food_service(input_data: FoodInput):
    return preprocess_food(input_data)


@app.post("/generate-recipe", response_model=RecipeGenerationServiceOutput)
async def generate_recipe(input_data: IngredientExtractionInput):
    """
    1) Extract ingredients from dish metadata (same input shape as /extract-ingredients)
    2) Generate a recipe from the extracted ingredients + dish metadata
    3) Return recipe + total cost (ingredient extraction + recipe generation)
    """
    timer = StepTimer()
    cost_acc = CostAccumulator()
    try:
        _validate_serving_size(input_data.serving_size)
        with timer.step("extract_ingredients_direct"):
            extracted, ingred_cost_usd = extract_ingredients_direct(
                input_data, model_name="gpt-5.1"
            )
        cost_acc.add("extract_ingredients_direct", ingred_cost_usd, model="gpt-4.1")
        
        if extracted.ingredients:
            total_amount = sum([ing.amount for ing in extracted.ingredients])
            if input_data.serving_size.unit == "g" or input_data.serving_size.unit == "ml":
                serving_size = {"value": total_amount, "unit": input_data.serving_size.unit}
            elif input_data.serving_size.unit == "per_serve":
                serving_size = {"value":total_amount, "unit":"g"}

        # Apply standard food transformation if needed
        transformed_ingredients = _transform_standard_food_ingredients(extracted.ingredients)

        req = RecipeGeneratorRequest(
            dish_name=input_data.dish_name,
            description=input_data.description,
            cuisine_type=input_data.cuisine_type,
            serving_size=serving_size,
            ingredients=transformed_ingredients or [],
        )
        
        model_name = "gpt5-low"
        with timer.step("recipe_generator"):
            recipe_output, recipe_cost_usd = recipe_generator(
                req, model_name=model_name
            )
        cost_acc.add("recipe_generator", recipe_cost_usd, model=model_name)

        total_cost_usd = float(ingred_cost_usd or 0.0) + float(recipe_cost_usd or 0.0)
        logger.info(
            f"[COST] /generate-recipe dish={input_data.dish_name!r} "
            f"ingredient_cost_usd={float(ingred_cost_usd or 0.0):.6f} "
            f"recipe_cost_usd={float(recipe_cost_usd or 0.0):.6f} "
            f"TOTAL={total_cost_usd:.6f} USD"
        )

        return RecipeGenerationServiceOutput(
            recipe_output=recipe_output,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        _write_run_log(timer, cost_acc, LOG_DIR)

    
@app.post("/calculate-nutrients", response_model=NutrientCalculationServiceOutput)
async def calculate_nutrients(input_data: NutrientCalculationInput):
    timer = StepTimer() 
    cost_acc = CostAccumulator()
    try:
        logger.info(f"Calculating nutrients for ingredients: {input_data.ingredients}")

        # Extract ingredient data for unit conversion
        ingredient_names = []
        weights = []
        units = []

        for ingredient in input_data.ingredients:
            if ingredient.amount is not None and ingredient.unit is not None:
                ingredient_names.append(ingredient.name)
                weights.append(ingredient.amount)
                units.append(ingredient.unit.value if hasattr(ingredient.unit, 'value') else str(ingredient.unit))

        # Perform unit conversion if there are ingredients with units to convert
        if ingredient_names and weights and units:
            from RAG.rag_portion import unit_convertor
            converted_results, _ = unit_convertor(
                text_queries=ingredient_names,
                weights=weights,
                units=units,
                k=1,
                fetch_k=1,
                model_name="gpt-4o-mini"
            )

            # Update ingredient amounts with converted values (in grams)
            for i, ingredient in enumerate(input_data.ingredients):
                if i < len(converted_results) and converted_results[i]:
                    # The converted weight should be the last element in the results list
                    converted_weight = converted_results[i][-1]
                    if isinstance(converted_weight, (int, float)) and converted_weight > 0:
                        ingredient.amount = converted_weight
                        # Update unit to grams since we've converted
                        from app.models.schemas import UnitEnum
                        ingredient.unit = UnitEnum.gram

        with timer.step("calculate_dish_nutrients"):
            nutrients, burning_rate = calculate_dish_nutrients(input_data.dish_name, input_data.ingredients)
        return NutrientCalculationServiceOutput(
            nutrients=nutrients,
            burning_rate=burning_rate
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        _write_run_log(timer, cost_acc, LOG_DIR)


@app.post("/serving-size-calculator", response_model=output_serving_size)
async def serving_size_calculator(input_data: NutrientCalculationInput) -> output_serving_size:
    """
    Compute serving size as the sum of all ingredient weights.
    Input format matches `/calculate-nutrients` (NutrientCalculationInput).

    Steps:
    - Convert ingredient amounts to grams using the same unit conversion logic as calculate_nutrients (unit_convertor).
    - Sum all converted weights.
    - Return output_serving_size(value=<sum>, unit="g")
    """
    timer = StepTimer()
    cost_acc = CostAccumulator()
    try:
        ingredient_names: List[str] = []
        weights: List[float] = []
        units: List[str] = []

        for ingredient in input_data.ingredients:
            if ingredient.amount is not None and ingredient.unit is not None:
                ingredient_names.append(ingredient.name)
                weights.append(float(ingredient.amount))
                units.append(ingredient.unit.value if hasattr(ingredient.unit, "value") else str(ingredient.unit))

        total_weight_g = 0.0
        if ingredient_names and weights and units:
            from RAG.rag_portion import unit_convertor

            with timer.step("unit_convertor"):
                converted_results, convert_cost_usd = unit_convertor(
                    text_queries=ingredient_names,
                    weights=weights,
                    units=units,
                    k=1,
                    fetch_k=1,
                    model_name="gpt-4o-mini",
                )
            # unit_convertor can include an LLM fallback; capture its cost if present
            if convert_cost_usd:
                cost_acc.add("unit_convertor", float(convert_cost_usd), model="gpt-4o-mini")

            for i in range(len(input_data.ingredients)):
                if i < len(converted_results) and converted_results[i]:
                    converted_weight = converted_results[i][-1]
                    if isinstance(converted_weight, (int, float)) and converted_weight > 0:
                        total_weight_g += float(converted_weight)
        else:
            # No convertible entries; return 0g
            total_weight_g = 0.0

        return output_serving_size(value=round(total_weight_g, 2), unit="g")
    finally:
        _write_run_log(timer, cost_acc, LOG_DIR)
    
@app.post("/ingredients-label-and-calculate-nutrients", response_model=ExtractAndLabelAndCalculateNutrientWithId)
async def ingredients_label_and_calculate_nutrients(input_data: IngredientsNutrientInput):
    """
    Full pipeline when ingredients are already provided (no dish_name/description):
      1) Convert unusual units to grams where possible
      2) Compute serving size (sum of converted weights)
      3) Calculate nutrients
      4) Detect allergens
      5) Determine diet compatibility
    """
    timer = StepTimer()
    cost_acc = CostAccumulator()
    try:
        dish_name = "custom_ingredients"
        _validate_serving_size(input_data.serving_size)

        ingredient_names: List[str] = []
        weights: List[float] = []
        units: List[str] = []

        for ingredient in input_data.ingredients:
            if ingredient.amount is not None and ingredient.unit is not None:
                ingredient_names.append(ingredient.name)
                weights.append(float(ingredient.amount))
                units.append(ingredient.unit.value if hasattr(ingredient.unit, "value") else str(ingredient.unit))

        converted_results: List[List[Any]] = []
        if ingredient_names and weights and units:
            from RAG.rag_portion import unit_convertor
            with timer.step("unit_convertor"):
                converted_results, convert_cost_usd = unit_convertor(
                    text_queries=ingredient_names,
                    weights=weights,
                    units=units,
                    k=1,
                    fetch_k=1,
                    model_name="gpt-4o-mini",
                )
            if convert_cost_usd:
                cost_acc.add("unit_convertor", float(convert_cost_usd), model="gpt-4o-mini")

        # Build converted ingredient lists (normalized to grams where possible)
        from app.models.schemas import UnitEnum, UnitEnum_all_units
        converted_ingredients: List[Ingredient] = []
        converted_ingredients_with_id: List[Ingredient_with_id] = []
        total_weight_g = 0.0

        for i, ing in enumerate(input_data.ingredients):
            amount = ing.amount
            unit_val = ing.unit.value if hasattr(ing.unit, "value") else str(ing.unit)
            unit_enum = None
            converted_weight = None

            if i < len(converted_results) and converted_results[i]:
                converted_weight = converted_results[i][-1]

            if isinstance(converted_weight, (int, float)) and converted_weight > 0:
                amount = float(converted_weight)
                unit_enum = UnitEnum.gram
                total_weight_g += float(converted_weight)
            else:
                # Fallback: keep original amount if it's already in grams/ml
                try:
                    unit_enum = UnitEnum(str(unit_val))
                except Exception:
                    unit_enum = UnitEnum.gram
                try:
                    if amount is not None and str(unit_val).lower() in {"g", "gram", "grams", "ml", "milliliter", "milliliters"}:
                        total_weight_g += float(amount)
                except Exception:
                    pass

            if amount is None:
                amount = 0.0

            # Convert sub-ingredients while preserving IDs for output and keeping a safe unit for calculations
            converted_subs: Optional[List[SubIngredient]] = None
            converted_subs_with_id: Optional[List[SubIngredient_with_ID]] = None
            if getattr(ing, "sub_ingredients", None):
                converted_subs = []
                converted_subs_with_id = []
                for sub in ing.sub_ingredients:
                    sub_amount = sub.amount
                    sub_unit_val = sub.unit.value if hasattr(sub.unit, "value") else str(sub.unit)
                    try:
                        sub_unit_enum = UnitEnum(str(sub_unit_val))
                    except Exception:
                        sub_unit_enum = UnitEnum.gram
                    try:
                        sub_unit_enum_all = UnitEnum_all_units(str(sub_unit_val))
                    except Exception:
                        sub_unit_enum_all = UnitEnum_all_units.gram

                    converted_subs.append(
                        SubIngredient(
                            name=sub.name,
                            amount=float(sub_amount),
                            unit=sub_unit_enum,
                            cook_method=getattr(sub, "cook_method", None),
                        )
                    )
                    converted_subs_with_id.append(
                        SubIngredient_with_ID(
                            id=int(sub.id),
                            name=sub.name,
                            amount=float(sub_amount),
                            unit=sub_unit_enum_all,
                            cook_method=getattr(sub, "cook_method", None),
                        )
                    )

            converted_ingredients.append(
                Ingredient(
                    name=ing.name,
                    amount=float(amount),
                    unit=unit_enum,
                    cook_method=getattr(ing, "cook_method", None),
                    sub_ingredients=converted_subs,
                )
            )
            converted_ingredients_with_id.append(
                Ingredient_with_id(
                    id=int(ing.id),
                    name=ing.name,
                    amount=float(amount),
                    unit=unit_enum,
                    cook_method=getattr(ing, "cook_method", None),
                    sub_ingredients=converted_subs_with_id,
                )
            )

        # If user provided a serving size in g/ml, scale all ingredient amounts to match it.
        scale_coef = None
        serving_size_value = round(total_weight_g, 1)
        serving_size_unit = "g"
        if getattr(input_data, "serving_size", None):
            input_serving_unit = input_data.serving_size.unit
            input_serving_value = input_data.serving_size.value
            if input_serving_unit in {"g", "ml"} and input_serving_value is not None:
                target_size = float(input_serving_value)
                serving_size_value = round(target_size, 1)
                serving_size_unit = input_serving_unit
                if total_weight_g > 0 and target_size > 0:
                    scale_coef = target_size / total_weight_g

        if scale_coef and scale_coef != 1:
            for ing in converted_ingredients:
                if ing.amount is not None:
                    ing.amount = float(ing.amount) * scale_coef
                if getattr(ing, "sub_ingredients", None):
                    for sub in ing.sub_ingredients or []:
                        if sub.amount is not None:
                            sub.amount = float(sub.amount) * scale_coef
            for ing in converted_ingredients_with_id:
                if ing.amount is not None:
                    ing.amount = float(ing.amount) * scale_coef
                if getattr(ing, "sub_ingredients", None):
                    for sub in ing.sub_ingredients or []:
                        if sub.amount is not None:
                            sub.amount = float(sub.amount) * scale_coef

        serving_size = output_serving_size(value=serving_size_value, unit=serving_size_unit)

        # Calculate nutrients
        with timer.step("calculate_dish_nutrients"):
            nutrients, burning_rate = calculate_dish_nutrients(dish_name, converted_ingredients)

        # Allergen detection
        ingredient_names_for_allergens = _get_ingredient_names_for_allergen_detection(converted_ingredients)
        if ingredient_names_for_allergens:
            with timer.step("detect_allergens_llm"):
                detection, allergen_cost_usd = await detect_allergens_llm(
                    dish_name=dish_name,
                    ingredients=ingredient_names_for_allergens,
                )
            cost_acc.add("detect_allergens_llm", allergen_cost_usd, model="allergen_labeling")
            allergens = detection.get("allergens", [])
        else:
            allergens = []

        # Diet labeling
        with timer.step("detect_diets"):
            diet_output, diet_cost_usd = await detect_diets(
                FoodLabelingInput(dish_name=dish_name, ingredients=converted_ingredients)
            )
        cost_acc.add("detect_diets", diet_cost_usd, model="diet_labeling")

       
        extracted_with_id = IngredientExtractionOutputWithId(
            ingredients=converted_ingredients_with_id,
        )

        return ExtractAndLabelAndCalculateNutrientWithId(
            ingredients=extracted_with_id,
            cuisine_type=input_data.cuisine_type,
            allergen_labels=AllergenLabelingOutput(allergen_labels=allergens),
            diet_labels=diet_output,
            nutrients=nutrients,
            burning_rate=burning_rate,
            serving_size=serving_size,
        )
    finally:
        _write_run_log(timer, cost_acc, LOG_DIR)


@app.post("/generate-allergen-labels",response_model=AllergenLabelingOutput)
async def generate_allergen_labels(input_data: FoodLabelingInput):
    timer = StepTimer()
    cost_acc = CostAccumulator()
    try:
        # Collect ingredient names for allergen detection
        ingredient_names = _get_ingredient_names_for_allergen_detection(input_data.ingredients)

        # If nothing to analyze, return empty list
        if not ingredient_names:
            return AllergenLabelingOutput(allergen_labels=[])

        # Use the rule-based allergen detector
        with timer.step("detect_allergens_llm"):
            detection, allergen_cost_usd = await detect_allergens_llm(
                dish_name=input_data.dish_name,
                ingredients=ingredient_names,
            )
        cost_acc.add("detect_allergens_llm", allergen_cost_usd, model="allergen_labeling")
        allergens = detection.get("allergens", [])

        return AllergenLabelingOutput(allergen_labels=allergens)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        _write_run_log(timer, cost_acc, LOG_DIR)
    
    
@app.post("/generate-diet-labels",response_model=DietLabelingOutput)
async def generate_diet_labels(input_data: FoodLabelingInput):
    timer = StepTimer()
    cost_acc = CostAccumulator()
    try:
        # Use cached-or-LLM diet detection helper with cost tracking
        with timer.step("detect_diets"):
            labels_output, model_cost_usd = await detect_diets(input_data)
        cost_acc.add("detect_diets", model_cost_usd, model="diet_labeling")
        return DietLabelingOutput(diet_labels=labels_output.diet_labels)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        _write_run_log(timer, cost_acc, LOG_DIR)


@app.post("/extract-ingredients-and-label-allergens", response_model=ExtractAndLabel)
async def extract_ingredients_label_allergens(input_data: IngredientExtractionInput):
    timer = StepTimer()
    cost_acc = CostAccumulator()
    try:
        _validate_serving_size(input_data.serving_size)
        # Step 1: Ingredient extraction with custom direct model
        with timer.step("extract_ingredients_direct"):
            extracted, ingred_cost_usd = extract_ingredients_direct(
                input_data, model_name="gpt-5.1"
            )
        cost_acc.add("extract_ingredients_direct", ingred_cost_usd, model="gpt-4.1")
        
        if extracted.ingredients:
            total_amount = sum([ing.amount for ing in extracted.ingredients])
            if input_data.serving_size.unit == "g" or input_data.serving_size.unit == "ml":
                serving_size = output_serving_size(value=total_amount, unit=input_data.serving_size.unit)
            elif input_data.serving_size.unit == "per_serve":
                serving_size = output_serving_size(value=total_amount, unit="g")

        # Collect ingredient names for allergen detection (before transformation)
        ingredient_names = _get_ingredient_names_for_allergen_detection(extracted.ingredients)

        # Apply standard food transformation if needed
        transformed_ingredients = _transform_standard_food_ingredients(extracted.ingredients)
        transformed_output = IngredientExtractionOutput(
            dish_name=extracted.dish_name,
            ingredients=transformed_ingredients,
            description=extracted.description,
            cuisine_type=extracted.cuisine_type
        )

        # If nothing to analyze, return empty list
        if not ingredient_names:
            return ExtractAndLabel(ingredients=transformed_output, allergen_labels=AllergenLabelingOutput(allergen_labels=[]), diet_labels=DietLabelingOutput(diet_labels=[]))

        # Use the rule-based allergen detector
        with timer.step("detect_allergens_llm"):
            detection, allergen_cost_usd = await detect_allergens_llm(
                dish_name=extracted.dish_name,
                ingredients=ingredient_names,
            )
        cost_acc.add("detect_allergens_llm", allergen_cost_usd, model="allergen_labeling")
        allergens = detection.get("allergens", [])

        return ExtractAndLabel(
            ingredients=transformed_output,
            allergen_labels=AllergenLabelingOutput(allergen_labels=allergens),
            diet_labels=DietLabelingOutput(diet_labels=[])
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        _write_run_log(timer, cost_acc, LOG_DIR)
    
@app.post("/extract-ingredients-and-label-diets", response_model=ExtractAndLabel)
async def extract_ingredients_label_diets(input_data: IngredientExtractionInput):
    timer = StepTimer()
    cost_acc = CostAccumulator()
    try:
        _validate_serving_size(input_data.serving_size)
        # Step 1: Ingredient extraction with custom direct model
        with timer.step("extract_ingredients_direct"):
            extracted, ingred_cost_usd = extract_ingredients_direct(
                input_data, model_name="gpt-5.1"
            )
        cost_acc.add("extract_ingredients_direct", ingred_cost_usd, model="gpt-4.1")

        # Apply standard food transformation if needed
        transformed_ingredients = _transform_standard_food_ingredients(extracted.ingredients)
        transformed_output = IngredientExtractionOutput(
            dish_name=extracted.dish_name,
            ingredients=transformed_ingredients,
            description=extracted.description,
            cuisine_type=extracted.cuisine_type
        )

        # Use cached-or-LLM diet detection helper with cost tracking
        with timer.step("detect_diets"):
            labels_output, model_cost_usd = await detect_diets(
                FoodLabelingInput(dish_name=transformed_output.dish_name, ingredients=transformed_output.ingredients)
            )
        cost_acc.add("detect_diets", model_cost_usd, model="diet_labeling")
        # log total cost
        logger.info(f"Total cost for diet labeling: {(model_cost_usd + ingred_cost_usd):.6f} USD")

        return ExtractAndLabel(
            ingredients=transformed_output,
            allergen_labels=AllergenLabelingOutput(allergen_labels=[]),
            diet_labels=DietLabelingOutput(diet_labels=labels_output.diet_labels)
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        _write_run_log(timer, cost_acc, LOG_DIR)
    
@app.post("/extract-ingredients-and-calculate-nutrients", response_model=ExtractAndCalculateNutrient)
async def extract_ingredients_calculate_nutrients(request: IngredientNutrientRequest):
    timer = StepTimer()
    cost_acc = CostAccumulator()
    try:
        _validate_serving_size(request.serving_size)
        
        logger.info(f"Extracting ingredients and calculating nutrients for dish: {request.dish_name} , source: {request.source}, description: {request.description}, cuisine_type: {request.cuisine_type}")
        state = get_vectordb_state()
        redis_client_food = state["redis_client_food"]
        # Exclude weight so that different requested portion sizes
        # for the same dish share the same cached base result.
        request_payload = request.model_dump(exclude={"serving_size"})
        cache_key = json.dumps(request_payload, sort_keys=True)
        stored_state = redis_client_food.hgetall(cache_key)
        
        if stored_state:
            branded = stored_state.get("branded")
            standard_serving_size = stored_state.get("standard_serving_size")
            standard_serving_size_unit = stored_state.get("standard_serving_size_unit")
            
            cost_usd = 0.0
            if request.serving_size.unit == "g" or request.serving_size.unit == "ml":
                inv_weight_factor = request.serving_size.value/100
                w = request.serving_size.value
                serving_size = output_serving_size(value=w, unit=request.serving_size.unit)
            elif request.serving_size.unit == "per_serve":
                if branded:
                    inv_weight_factor = standard_serving_size/100
                    serving_size = output_serving_size(value=standard_serving_size, unit=standard_serving_size_unit)
                else:
                    with timer.step("find_weight_per_serve"):
                        w, unit, cost_usd = find_weight_per_serve(request.dish_name, model_name="gpt5-low")
                    cost_acc.add("find_weight_per_serve", cost_usd, model="gpt5-low")
                    inv_weight_factor = w/100
                    serving_size = output_serving_size(value=w, unit=unit)
            else:
                with timer.step("find_weight_per_serve"):
                    w, unit, cost_usd = find_weight_per_serve(request.dish_name, model_name="gpt5-low")
                cost_acc.add("find_weight_per_serve", cost_usd, model="gpt5-low")
                inv_weight_factor = w/100
                serving_size = output_serving_size(value=w, unit=unit)
            
            ingredients = stored_state.get("ingredients")
            cost_raw = stored_state.get("total_cost_usd")
            nutrients = stored_state.get("nutrients")
            burning_rate = stored_state.get("burning_rate")
            if ingredients and cost_raw and nutrients and burning_rate:
                extracted = IngredientExtractionOutput.model_validate_json(ingredients)
                nutrients = NutrientOutput.model_validate_json(nutrients)
                ingred_cost_usd = float(cost_raw)
                burning_rate = float(burning_rate)

                # Apply standard food transformation if needed
                transformed_ingredients = _transform_standard_food_ingredients(extracted.ingredients)
                extracted.ingredients = transformed_ingredients

                # Convert the ingredients and nutrients back to the original amount.
                for ing in extracted.ingredients:
                    ing.amount = round(ing.amount * inv_weight_factor, 2)
                    if ing.sub_ingredients:
                        for sub_ing in ing.sub_ingredients:
                            sub_ing.amount = round(sub_ing.amount * inv_weight_factor, 2)

                for nutrient in nutrients.nutrients:
                    nutrient.value = round(nutrient.value * inv_weight_factor, 3)

                burning_rate = round(burning_rate * inv_weight_factor)
                total_cost_usd = ingred_cost_usd + cost_usd
                cost_acc.add("cache_total_cost_usd", total_cost_usd, model="cache")
                logger.info(
                    "[CACHE] /extract-ingredients-and-calculate-nutrients HIT "
                    f"dish={extracted.dish_name!r} total_cost_usd={total_cost_usd:.6f}"
                )
                logger.info("****************************************************************************************************")
                logger.info("****************************************************************************************************")
                return ExtractAndCalculateNutrient(
                    ingredients=extracted,
                    nutrients=nutrients,
                    burning_rate=burning_rate,
                    serving_size=serving_size,
                )
            else:
                pass
        
        # Step 1: Ingredient extraction with dataset single-ingredient shortcut (fast path)
        with timer.step("try_single_ingredient_from_dataset"):
            shortcut = try_extract_single_ingredient_from_dataset(request)

        if shortcut is not None:
            nut_extracted, ingred_cost_usd = shortcut
            cost_acc.add("try_single_ingredient_from_dataset", float(ingred_cost_usd or 0.0), model="dataset_match")
            with timer.step("extract_ingredients_direct"):
                extracted, ingred_cost_usd = extract_ingredients_direct(
                    request, model_name="gpt-5.1"
                )   
            cost_acc.add("extract_ingredients_direct", ingred_cost_usd, model="gpt5-low")
            total_amount = sum([ing.amount for ing in extracted.ingredients])
            nut_extracted.ingredients[0].amount = total_amount

        else:
            # Step 1b: Ingredient extraction with custom direct model
            with timer.step("extract_ingredients_direct"):
                extracted, ingred_cost_usd = extract_ingredients_direct(
                    request, model_name="gpt-5.1"
                )
            
            nut_extracted = extracted.model_copy(deep=True)
            cost_acc.add("extract_ingredients_direct", ingred_cost_usd, model="gpt5-low")

        # Step 2: Decompose any composite ingredients
        # flattened_ingredients = await decompose_composite_ingredients(extracted)
        if extracted.ingredients:
            total_amount = sum([ing.amount for ing in extracted.ingredients])
            if request.serving_size.unit == "g" or request.serving_size.unit == "ml":
                serving_size = output_serving_size(value=total_amount, unit=request.serving_size.unit)
            elif request.serving_size.unit == "per_serve":
                serving_size = output_serving_size(value=total_amount, unit="g")
            
        
            weight_factor = 100/total_amount
            inv_weight_factor = 1/weight_factor
            
            for ing in extracted.ingredients:
                ing.amount = round(ing.amount * weight_factor, 2)
                
                if ing.sub_ingredients:
                    for sub_ing in ing.sub_ingredients:
                        sub_ing.amount = round(sub_ing.amount * weight_factor, 2)

            for ing in nut_extracted.ingredients:
                ing.amount = round(ing.amount * weight_factor, 2)
                
                if ing.sub_ingredients:
                    for sub_ing in ing.sub_ingredients:
                        sub_ing.amount = round(sub_ing.amount * weight_factor, 2)            

        
        with timer.step("calculate_dish_nutrients"):
            nutrients, burning_rate = calculate_dish_nutrients(nut_extracted.dish_name, nut_extracted.ingredients)
        total_agent_cost = float(ingred_cost_usd or 0.0)

        # 2) RAG cost (embeddings + LLM inside rag_system)
        rag_cost = get_rag_cost_summary(reset=True)
        rag_total = float(rag_cost.get("rag_total_cost_usd", 0.0) or 0.0)
        cost_acc.add("rag_total_cost_usd", rag_total, model="rag")
        total_cost_usd = total_agent_cost + rag_total

        # Apply standard food transformation if needed (before caching)
        transformed_ingredients = _transform_standard_food_ingredients(extracted.ingredients)
        transformed_output = IngredientExtractionOutput(
            dish_name=extracted.dish_name,
            ingredients=transformed_ingredients,
            description=extracted.description,
            cuisine_type=extracted.cuisine_type
        )

        logger.info(
            "[COST] /extract-ingredients-and-calculate-nutrients "
            f"dish={transformed_output.dish_name!r} "
            f"ingredient_model_cost_usd={total_agent_cost:.6f} "
            f"rag_cost={rag_cost} TOTAL={total_cost_usd:.6f} USD"
        )
        # everything will be cached per 100g of the dish.
        cached_results = {"ingredients": json.dumps(transformed_output.model_dump()), "total_cost_usd": str(total_cost_usd), "nutrients": json.dumps(nutrients.model_dump()), "burning_rate": str(burning_rate)}
        redis_client_food.hmset(cache_key, cached_results)

        # Use transformed ingredients for the final response
        extracted = transformed_output
        
        # Convert the ingredients and nutrients back to the original amount.
        for ing in extracted.ingredients:
                ing.amount = round(ing.amount * inv_weight_factor, 2)
                if ing.sub_ingredients:
                    for sub_ing in ing.sub_ingredients:
                        sub_ing.amount = round(sub_ing.amount * inv_weight_factor, 2)
        
        for nutrient in nutrients.nutrients:
            nutrient.value = round(nutrient.value * inv_weight_factor, 3)
        
        burning_rate = round(burning_rate * inv_weight_factor)
        
        # ---- END COST COMPUTATION ----
        logger.info("****************************************************************************************************")
        logger.info("****************************************************************************************************")
        return ExtractAndCalculateNutrient(
            ingredients=extracted,
            nutrients=nutrients,
            burning_rate=burning_rate,
            serving_size=serving_size,
            # total_cost_usd=total_cost_usd,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        _write_run_log(timer, cost_acc, LOG_DIR)
    
@app.post("/extract-combo-ingredients-label-and-calculate-nutrients", response_model=ExtractAndLabelAndCalculateNutrient)
def extract_combo_ingredients_label_and_calculate_nutrients(request: IngredientNutrientRequest):
    """
    Full pipeline:
      1) Extract ingredients
      2) Calculate nutrients
      3) Detect allergens
      4) Determine diet compatibility
    """
    timer = StepTimer()
    cost_acc = CostAccumulator()
    try:
        decomposed_requests, food_dec_cost_usd = food_decomposer(request)
        logger.info("decomposition ended")
        if food_dec_cost_usd:
            cost_acc.add("food_decomposer", float(food_dec_cost_usd), model="food_decomposer_llm")
        decomposed_items = decomposed_requests.items
        if len(decomposed_items) > 1:
            def _run_item_sync(item: IngredientNutrientRequest):
                print(f"Running item: {item.dish_name}")
                item_timer = StepTimer()
                item_cost = CostAccumulator()
                result = asyncio.run(
                    _run_full_pipeline_for_request(
                        item,
                        item_timer,
                        item_cost,
                        include_rag_cost=True,
                    )
                )
                print(f"Result: {result.ingredients.dish_name}")
                return result, item_cost

            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=min(8, len(decomposed_items))) as executor:
                futures = [executor.submit(_run_item_sync, item) for item in decomposed_items]
                results_with_costs = [f.result() for f in futures]
            results = []
            for idx, (result, item_cost) in enumerate(results_with_costs, start=1):
                results.append(result)
                cost_acc.add(
                    f"combo_item_{idx}_{result.ingredients.dish_name}_total_cost_usd",
                    item_cost.total_cost(),
                    model="combo",
                )

            return _combine_combo_results(request, results)

        return asyncio.run(_run_full_pipeline_for_request(request, timer, cost_acc, include_rag_cost=True))

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Full pipeline failed: {str(e)}")
    finally:
        _write_run_log(timer, cost_acc, LOG_DIR)

@app.post("/filter-ingredients", response_model=SearchFoodResponse)
async def filter_ingredients(request: SearchFoodRequest) -> SearchFoodResponse:
    """
    Find the most similar USDA food descriptions for a given free‑text query.
    Uses the precomputed search_dataset.json built from food.csv.

    Semantics:
    - First, find all foods in the dataset that match the query (substring match on the
      lowercased description) and compute a similarity score for each.
    - Sort all matches by similarity (highest first).
    - Paginate over this sorted list of matches, where `page_size` defines how many
      matches are returned per page.
    - `total_elements` is the total number of matching foods across the whole dataset,
      and `total_pages` is derived from this count and `page_size`.
    """
    timer = StepTimer()
    cost_acc = CostAccumulator()
    try:
        query = (request.query or "").strip()
        if not query:
            raise HTTPException(status_code=400, detail="Query must not be empty.")

        logger.info(f"finding most similar food names for query: {query!r}")

        state = get_vectordb_state()
        search_dataset = state.get("search_dataset") or {}
        food_names: List[str] = state.get("food_names") 
        lowercase_food_names: List[str] = state.get("lowercase_food_names")

        if not search_dataset or not food_names:
            raise HTTPException(
                status_code=500,
                detail="Search dataset is not loaded. Please ensure search_dataset.json exists.",
            )

        q_lower = query.lower()
        page = request.page
        page_size = request.page_size

        # 1) Find all matching foods across the whole dataset and score them
        scored: List[tuple[float, str]] = []
        for name, name_lower in zip(food_names, lowercase_food_names):
            if q_lower in name_lower:
                score = _string_similarity(q_lower, name_lower)
                scored.append((score, name))

        total_matches = len(scored)

        # No matches at all
        if total_matches == 0:
            return SearchFoodResponse(
                query=query,
                results=[],
                pagable={
                    "page": page,
                    "page_size": page_size,
                    "found_elements": 0,
                    "total_elements": 0,
                    "total_pages": 0,
                },
            )

        # 2) Sort all matches by similarity (highest first)
        scored.sort(key=lambda x: x[0], reverse=True)

        # 3) Compute pagination over the full list of matches
        total_pages = (total_matches + page_size - 1) // page_size

        # If requested page is beyond the available pages, return empty result set
        if page > total_pages:
            return SearchFoodResponse(
                query=query,
                results=[],
                pagable={
                    "page": page,
                    "page_size": page_size,
                    "found_elements": 0,
                    "total_elements": total_matches,
                    "total_pages": total_pages,
                },
            )

        start_idx = (page - 1) * page_size
        end_idx = min(start_idx + page_size, total_matches)
        page_scored = scored[start_idx:end_idx]

        results: List[FoodSearchResult] = []
        for score, name in page_scored:
            meta = search_dataset.get(name)
            if not meta:
                continue
            results.append(
                FoodSearchResult(
                    description=name,
                    data_type=str(meta.get("data_type", "")),
                    fdc_id=str(meta.get("fdc_id", "")),
                    score=round(float(score), 4),
                )
            )

        return SearchFoodResponse(
            query=query,
            results=results,
            pagable={
                "page": page,
                "page_size": page_size,
                "found_elements": len(results),
                "total_elements": total_matches,
                "total_pages": total_pages,
            },
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"/search-food failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        _write_run_log(timer, cost_acc, LOG_DIR)


@app.post("/conversion-factors", response_model=ConversionFactorsResponse)
async def conversion_factors(request: ConversionFactorsRequest) -> ConversionFactorsResponse:
    """
    Return the permitted conversion-factor units for a given ingredient/food name.
    Reuses the same vector-db portion lookup used elsewhere in the app.
    """
    timer = StepTimer()
    cost_acc = CostAccumulator()
    try:
        name = (request.name or "").strip()
        if not name:
            raise HTTPException(status_code=400, detail="Name must not be empty.")

        logger.info(f"getting conversion factors for name: {name!r}")
        with timer.step("get_conversion_factors_for_query_with_match"):
            matched_name, factors = get_conversion_factors_for_query_with_match(name)
        factors.extend(["ml", "g"])
        return ConversionFactorsResponse(name=(matched_name or name), conversion_factors=factors)
    finally:
        _write_run_log(timer, cost_acc, LOG_DIR)

@app.post("/extract-ingredients-label-and-calculate-nutrients", response_model=ExtractAndLabelAndCalculateNutrient)
async def extract_ingredients_label_and_calculate_nutrients(request: IngredientNutrientRequest):
    """
    Full pipeline:
      1) Extract ingredients
      2) Calculate nutrients
      3) Detect allergens
      4) Determine diet compatibility
    """
    branded = False
    standard_serving_size = None
    standard_serving_size_unit = None
    timer = StepTimer()
    cost_acc = CostAccumulator()
    try:
        _validate_serving_size(request.serving_size)
        logger.info(
            "[PIPELINE] Starting full pipeline for dish=%r source=%r description=%r cuisine=%r",
            request.dish_name,
            request.source,
            request.description,
            request.cuisine_type,
        )

        state = get_vectordb_state()
        redis_client_total = state["redis_client_total"]

        # Exclude weight so that different requested portion sizes
        # for the same dish share the same cached base result.
        request_payload = request.model_dump(exclude={"serving_size"})
        cache_key = json.dumps(request_payload, sort_keys=True)
        stored_state = redis_client_total.hgetall(cache_key)

        if stored_state:
            # Retrieve and parse branded metadata
            branded_raw = stored_state.get("branded")
            branded = (branded_raw == "1")
            
            standard_serving_size_raw = stored_state.get("standard_serving_size")
            try:
                standard_serving_size = float(standard_serving_size_raw)
            except (ValueError, TypeError):
                standard_serving_size = 100.0
            
            standard_serving_size_unit = stored_state.get("standard_serving_size_unit")

            _validate_serving_size(request.serving_size)
            cost_usd = 0.0
            # Determine scaling factor and serving size from request
            if request.serving_size.unit in ("g", "ml"):
                inv_weight_factor = request.serving_size.value / 100
                w = request.serving_size.value
                serving_size = output_serving_size(value=w, unit=request.serving_size.unit)
            elif request.serving_size.unit == "per_serve":
                if branded:
                    inv_weight_factor = standard_serving_size / 100
                    serving_size = output_serving_size(value=standard_serving_size, unit=standard_serving_size_unit)
                else:
                    with timer.step("find_weight_per_serve"):
                        w, unit, cost_usd = find_weight_per_serve(request.dish_name, model_name="gpt5-low")
                    cost_acc.add("find_weight_per_serve", cost_usd, model="gpt5-low")
                    inv_weight_factor = w / 100
                    serving_size = output_serving_size(value=w, unit=unit)
            else:
                if branded:
                    inv_weight_factor = standard_serving_size / 100
                    serving_size = output_serving_size(value=standard_serving_size, unit=standard_serving_size_unit)
                else:
                    with timer.step("find_weight_per_serve"):
                        w, unit, cost_usd = find_weight_per_serve(request.dish_name, model_name="gpt5-low")
                    cost_acc.add("find_weight_per_serve", cost_usd, model="gpt5-low")
                    inv_weight_factor = w / 100
                    serving_size = output_serving_size(value=w, unit=unit)

            ingredients_raw = stored_state.get("ingredients")
            cost_raw = stored_state.get("total_cost_usd")
            nutrients_raw = stored_state.get("nutrients for 100g")
            burning_rate_raw = stored_state.get("burning_rate")
            allergens_raw = stored_state.get("allergen_labels")
            diet_raw = stored_state.get("diet_labels")

            if (
                ingredients_raw
                and cost_raw
                and nutrients_raw
                and burning_rate_raw
                and allergens_raw
                and diet_raw
            ):
                extracted = IngredientExtractionOutput.model_validate_json(ingredients_raw)
                nutrients = NutrientOutput.model_validate_json(nutrients_raw)
                ingred_cost_usd = float(cost_raw)
                burning_rate = float(burning_rate_raw)

                # Apply standard food transformation if needed
                transformed_ingredients = _transform_standard_food_ingredients(extracted.ingredients)
                extracted.ingredients = transformed_ingredients

                allergen_list = json.loads(allergens_raw)
                allergen_output = AllergenLabelingOutput(allergen_labels=allergen_list)

                diet_dict = json.loads(diet_raw)
                diet_output = DietLabelingOutput.model_validate(diet_dict)

                # Scale ingredients and nutrients back to requested amount.
                for ing in extracted.ingredients:
                    ing.amount = (ing.amount or 0.0) * inv_weight_factor
                    if ing.sub_ingredients:
                        for sub_ing in ing.sub_ingredients:
                            sub_ing.amount = (sub_ing.amount or 0.0) * inv_weight_factor

                for nutrient in nutrients.nutrients:
                    nutrient.value = (nutrient.value or 0.0) * inv_weight_factor

                _apply_rounding_rules_to_output(nutrients, extracted.ingredients)

                burning_rate = round(burning_rate * inv_weight_factor)
                total_cost_usd = ingred_cost_usd + cost_usd
                cost_acc.add("cache_total_cost_usd", total_cost_usd, model="cache")

                logger.info(
                    "[CACHE] /extract-ingredients-label-and-calculate-nutrients HIT "
                    f"dish={extracted.dish_name!r} total_cost_usd={total_cost_usd:.6f}"
                )
                logger.info("****************************************************************************************************")
                logger.info("****************************************************************************************************")

                return ExtractAndLabelAndCalculateNutrient(
                    ingredients=extracted,
                    allergen_labels=allergen_output,
                    diet_labels=diet_output,
                    nutrients=nutrients,
                    burning_rate=burning_rate,
                    serving_size=serving_size,
                )

        # ---- CACHE MISS: run full pipeline ----
        # 1) Ingredient extraction
        # Step 1: Ingredient extraction with dataset single-ingredient shortcut (fast path)
        with timer.step("try_single_ingredient_from_dataset"):
            shortcut = try_extract_single_ingredient_from_dataset(request)

        if shortcut is not None:
            nut_extracted, ingred_cost_usd, metadata, standard_serving_size, standard_serving_size_unit = shortcut
            cost_acc.add("try_single_ingredient_from_dataset", float(ingred_cost_usd or 0.0), model="dataset_match")
            if not metadata:
                with timer.step("extract_ingredients_direct"):
                    extracted, ingred_cost_usd = extract_ingredients_direct(
                        request, model_name="gpt-5.1"
                    )   
                cost_acc.add("extract_ingredients_direct", ingred_cost_usd, model="gpt-5.1")
                total_amount = sum([ing.amount for ing in extracted.ingredients])
                nut_extracted.ingredients[0].amount = total_amount
            else:
                branded = True
                nutrients, burning_rate = metadata
                 # metadata is (NutrientOutput, burning_rate) from branded food logic
                extracted = nut_extracted.model_copy(deep=True) # The shortcut already provided the structured ingredients
                # Serving size is implicitly handled because branded food extraction 
                # matches the CSV serving size. We rely on the standard logic below 
                # to scale from total_amount -> 100g -> requested serve.
        else:
            # Step 1b: Ingredient extraction with custom direct model
            with timer.step("extract_ingredients_direct"):
                extracted, ingred_cost_usd = extract_ingredients_direct(
                    request, model_name="gpt-5.1"
                )
            
            nut_extracted = extracted.model_copy(deep=True)
            cost_acc.add("extract_ingredients_direct", ingred_cost_usd, model="gpt-5.1")

        if extracted.ingredients:
            total_amount = sum([ing.amount for ing in extracted.ingredients])
            if branded:
                serving_size =  output_serving_size(value=total_amount, unit=standard_serving_size_unit)
            else:
                
                if request.serving_size.unit == "g" or request.serving_size.unit == "ml":
                    serving_size = output_serving_size(value=total_amount, unit=request.serving_size.unit)
                elif request.serving_size.unit == "per_serve":
                    serving_size = output_serving_size(value=total_amount, unit="g")
                else:
                    serving_size = output_serving_size(value=total_amount, unit="g")

            weight_factor = 100/total_amount
            inv_weight_factor = 1/weight_factor
            
            for ing in extracted.ingredients:
                ing.amount = round(ing.amount * weight_factor, 2)
                
                if ing.sub_ingredients:
                    for sub_ing in ing.sub_ingredients:
                        sub_ing.amount = round(sub_ing.amount * weight_factor, 2)
                
            for ing in nut_extracted.ingredients:
                    ing.amount = round(ing.amount * weight_factor, 2)
                    
                    if ing.sub_ingredients:
                        for sub_ing in ing.sub_ingredients:
                            sub_ing.amount = round(sub_ing.amount * weight_factor, 2)

        # 2) Nutrient calculation
        if branded:
            nuts, burns = metadata
            for nutrient in nuts.nutrients:
                nutrient.value = round(nutrient.value , 3)

            nutrients, burning_rate = nuts, burns
        else:
            with timer.step("calculate_dish_nutrients"):
                nutrients, burning_rate = calculate_dish_nutrients(
                    nut_extracted.dish_name, nut_extracted.ingredients
                )

        # 3) Rule-based allergen detection
        ingredient_names = _get_ingredient_names_for_allergen_detection(extracted.ingredients)

        if ingredient_names:
            with timer.step("detect_allergens_llm"):
                allergen_detection, allergen_cost_usd = await detect_allergens_llm(
                    dish_name=extracted.dish_name,
                    ingredients=ingredient_names,
                )
            cost_acc.add("detect_allergens_llm", allergen_cost_usd, model="allergen_labeling")
            allergen_labels = allergen_detection.get("allergens", [])
        else:
            allergen_labels = []

        # 4) Diet labeling via cached detector
        with timer.step("detect_diets"):
            diet_output, diet_cost_usd = await detect_diets(
                FoodLabelingInput(
                    dish_name=extracted.dish_name,
                    ingredients=extracted.ingredients,
                )
            )
        cost_acc.add("detect_diets", diet_cost_usd, model="diet_labeling")

        # ---- COST COMPUTATION (ingredients + diet + RAG) ----
        total_agent_cost = float(ingred_cost_usd or 0.0) + float(diet_cost_usd or 0.0)

        rag_cost = get_rag_cost_summary(reset=True)
        rag_total = float(rag_cost.get("rag_total_cost_usd", 0.0) or 0.0)
        cost_acc.add("rag_total_cost_usd", rag_total, model="rag")
        total_cost_usd = total_agent_cost + rag_total

        # Apply standard food transformation if needed (before caching)
        transformed_ingredients = _transform_standard_food_ingredients(extracted.ingredients)
        transformed_output = IngredientExtractionOutput(
            dish_name=extracted.dish_name,
            ingredients=transformed_ingredients,
            description=extracted.description,
            cuisine_type=extracted.cuisine_type
        )

        logger.info(
            "[COST] Full pipeline /extract-ingredients-label-and-calculate-nutrients "
            f"dish={transformed_output.dish_name!r} "
            f"ingredient_model_cost_usd={float(ingred_cost_usd or 0.0):.6f} "
            f"diet_model_cost_usd={float(diet_cost_usd or 0.0):.6f} "
            f"rag_cost={rag_cost} "
            f"TOTAL={total_cost_usd:.6f} USD"
        )

        # Cache results per 100 g of dish
        try:
            cached_results = {
                "ingredients": json.dumps(transformed_output.model_dump()),
                "total_cost_usd": str(total_cost_usd),
                "nutrients for 100g": json.dumps(nutrients.model_dump()),
                "burning_rate": str(burning_rate),
                "allergen_labels": json.dumps(allergen_labels),
                "diet_labels": json.dumps(diet_output.model_dump()),
                "standard_serving_size": str(standard_serving_size) if standard_serving_size is not None else "",
                "standard_serving_size_unit": standard_serving_size_unit or "",
                "branded": "1" if branded else "0",
            }
            redis_client_total.hmset(cache_key, cached_results)
        except Exception as e:
            logger.warning(f"Redis hmset failed in full pipeline cache: {e}")

        # Use transformed ingredients for the final response
        extracted = transformed_output

        # Scale to requested serve
        for ing in extracted.ingredients:
            ing.amount = (ing.amount or 0.0) * inv_weight_factor
            if ing.sub_ingredients:
                for sub_ing in ing.sub_ingredients:
                    sub_ing.amount = (sub_ing.amount or 0.0) * inv_weight_factor

        for nutrient in nutrients.nutrients:
            nutrient.value = (nutrient.value or 0.0) * inv_weight_factor

        _apply_rounding_rules_to_output(nutrients, extracted.ingredients)

        burning_rate = round(burning_rate * inv_weight_factor)

        return ExtractAndLabelAndCalculateNutrient(
            ingredients=extracted,
            allergen_labels=AllergenLabelingOutput(allergen_labels=allergen_labels),
            diet_labels=diet_output,
            nutrients=nutrients,
            burning_rate=burning_rate,
            serving_size=serving_size,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Full pipeline failed: {str(e)}")
    finally:
        _write_run_log(timer, cost_acc, LOG_DIR)


@app.get("/health")
def health_check():
    timer = StepTimer()
    cost_acc = CostAccumulator()
    try:
        return {"status": "healthy"}
    finally:
        _write_run_log(timer, cost_acc, LOG_DIR)


@app.post("/cache-cleaner")
def cache_cleaner():
    """
    Flush all Redis DBs used by the app, including serving-size cache (db=5).
    Mirrors utils/reset_redis_cache.py.
    """
    host = os.getenv("REDIS_HOST", "localhost")
    port = int(os.getenv("REDIS_PORT", 6379))
    password = os.getenv("REDIS_PASSWORD")

    results = {"flushed": [], "failed": []}
    for db in (0, 1, 2, 3, 4, 5, 6, 7):
        try:
            kwargs = {
                "host": host,
                "port": port,
                "db": db,
                "decode_responses": True,
            }
            if password:
                kwargs["password"] = password
            client = redis.Redis(**kwargs)
            client.flushdb()
            results["flushed"].append(db)
        except Exception as e:
            results["failed"].append({"db": db, "error": str(e)})

    return results

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
