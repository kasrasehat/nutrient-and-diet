from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
from fastapi.responses import JSONResponse, RedirectResponse
import openai
import os
from openai import OpenAI
from agents import Agent, Runner, Handoff, Tool
from agents.usage import Usage
from agents.items import ModelResponse
from typing import Dict, List, Any
from difflib import SequenceMatcher
from logging_config import get_logger
from app.models.schemas import (
    IngredientExtractionInput,
    IngredientExtractionOutput,
    NutrientOutput,
    NutrientCalculationInput,
    IngredientNutrientRequest,
    FoodLabelingInput,
    AllergenLabelingOutput,
    DietLabelingOutput,
    ExtractAndCalculateNutrient,
    ExtractAndLabel,
    ExtractAndLabelAndCalculateNutrient,
    SearchFoodRequest,
    SearchFoodResponse,
    FoodSearchResult,
    output_serving_size,
    Ingredient_extractor_service_output,
    NutrientCalculationServiceOutput,
)
from app.agents.ingredient_agent import agent, decomposer
from app.agents.nutrient_calc import nutrient_calc_agent
from app.agents.labeling_agent import allergen_labeling_agent, diet_labeling_agent
from app.agents.custom_allergen_find import detect_allergens
from app.agents.custom_nutrient_calc import calculate_dish_nutrients
from app.agents.custom_ingred_find import extract_ingredients_direct, find_weight_per_serve
from app.agents.custom_diet_labeling import detect_diets
from RAG.rag_system import get_rag_cost_summary
import json
import uvicorn
from RAG.rag_system import get_vectordb_state

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
from agents import set_tracing_export_api_key

logger = get_logger(__name__)

set_tracing_export_api_key(OPENAI_API_KEY)


def _string_similarity(a: str, b: str) -> float:
    """
    Compute a simple similarity ratio between two strings using SequenceMatcher.
    """
    return SequenceMatcher(None, a, b).ratio()

# -------- Cost computation helpers --------

# USD prices per 1M tokens (approximate; update to match your account)
MODEL_PRICING: Dict[str, Dict[str, float]] = {
    # All agents in this app are configured to use gpt-4.1
    "gpt-4.1": {
        "input_per_million": 5.0,   # $5.00 / 1M input tokens
        "output_per_million": 15.0, # $15.00 / 1M output tokens
    },
}


def _sum_usage(responses: List[ModelResponse]) -> Usage:
    """Aggregate token usage across all model responses from an agent run."""
    total = Usage()
    for r in responses:
        total.add(r.usage)
    return total


def _cost_for_model(model_name: Any, usage: Usage) -> Dict[str, Any]:
    """
    Compute USD cost for a given model + Usage.
    Returns a dict with model, token counts, and cost breakdown.
    """
    model_name_str = str(model_name)
    pricing = MODEL_PRICING.get(model_name_str)
    data: Dict[str, Any] = {
        "model": model_name_str,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "input_cost": None,
        "output_cost": None,
        "total_cost": None,
    }
    if not pricing:
        return data

    in_price = pricing["input_per_million"]
    out_price = pricing["output_per_million"]

    input_cost = usage.input_tokens / 1_000_000 * in_price
    output_cost = usage.output_tokens / 1_000_000 * out_price

    data["input_cost"] = input_cost
    data["output_cost"] = output_cost
    data["total_cost"] = input_cost + output_cost
    return data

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


# Route to redirect root to API documentation
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.post("/extract-ingredients", response_model=Ingredient_extractor_service_output)
async def extract_and_clean_ingredients(input_data: IngredientExtractionInput):
    try:
        # Step 1: Ingredient extraction with custom direct model
        extracted, ingred_cost_usd = extract_ingredients_direct(
            input_data, model_name="gpt-4.1"
        )
        
        if extracted.ingredients:
            total_amount = sum([ing.amount for ing in extracted.ingredients])
            if input_data.serving_size.unit == "g" or input_data.serving_size.unit == "ml":
                serving_size = output_serving_size(value=total_amount, unit=input_data.serving_size.unit)
            elif input_data.serving_size.unit == "per_serve":
                serving_size = output_serving_size(value=total_amount, unit="g")

        return Ingredient_extractor_service_output(
            ingredients=extracted,
            serving_size=serving_size
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Extraction or decomposition failed: {str(e)}")

    
@app.post("/calculate-nutrients", response_model=NutrientCalculationServiceOutput)
async def calculate_nutrients(input_data: NutrientCalculationInput):
    try:        
        logger.info(f"Calculating nutrients for ingredients: {input_data.ingredients}")
        nutrients, burning_rate = calculate_dish_nutrients(input_data.dish_name, input_data.ingredients)
        return NutrientCalculationServiceOutput(
            nutrients=nutrients,
            burning_rate=burning_rate
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    
@app.post("/generate-allergen-labels",response_model=AllergenLabelingOutput)
async def generate_allergen_labels(input_data: FoodLabelingInput):
    try:
        # Collect ingredient names and any sub-ingredient names into a flat list
        ingredient_names: List[str] = []
        for ing in input_data.ingredients:
            if ing.name:
                ingredient_names.append(ing.name)
            if ing.sub_ingredients:
                for sub in ing.sub_ingredients:
                    if sub.name:
                        ingredient_names.append(sub.name)

        # If nothing to analyze, return empty list
        if not ingredient_names:
            return AllergenLabelingOutput(allergen_labels=[])

        # Use the rule-based allergen detector
        detection = detect_allergens(ingredient_names)
        allergens = detection.get("allergens", [])

        return AllergenLabelingOutput(allergen_labels=allergens)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    
@app.post("/generate-diet-labels",response_model=DietLabelingOutput)
async def generate_diet_labels(input_data: FoodLabelingInput):
    try:
        # Use cached-or-LLM diet detection helper with cost tracking
        labels_output, model_cost_usd = await detect_diets(input_data)
        return DietLabelingOutput(diet_labels=labels_output.diet_labels)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/extract-ingredients-and-label-allergens", response_model=ExtractAndLabel)
async def extract_ingredients_label_allergens(input_data: IngredientExtractionInput):
    try:
        # Step 1: Ingredient extraction with custom direct model
        extracted, ingred_cost_usd = extract_ingredients_direct(
            input_data, model_name="gpt-4.1"
        )
        
        if extracted.ingredients:
            total_amount = sum([ing.amount for ing in extracted.ingredients])
            if input_data.serving_size.unit == "g" or input_data.serving_size.unit == "ml":
                serving_size = output_serving_size(value=total_amount, unit=input_data.serving_size.unit)
            elif input_data.serving_size.unit == "per_serve":
                serving_size = output_serving_size(value=total_amount, unit="g")

        # Collect ingredient names and any sub-ingredient names into a flat list
        ingredient_names: List[str] = []
        for ing in extracted.ingredients:
            if ing.name:
                ingredient_names.append(ing.name)
            if ing.sub_ingredients:
                for sub in ing.sub_ingredients:
                    if sub.name:
                        ingredient_names.append(sub.name)

        # If nothing to analyze, return empty list
        if not ingredient_names:
            return ExtractAndLabel(ingredients=extracted, allergen_labels=AllergenLabelingOutput(allergen_labels=[]), diet_labels=DietLabelingOutput(diet_labels=[]))

        # Use the rule-based allergen detector
        detection = detect_allergens(ingredient_names)
        allergens = detection.get("allergens", [])
        
        return ExtractAndLabel(
            ingredients=extracted,
            allergen_labels=AllergenLabelingOutput(allergen_labels=allergens),
            diet_labels=DietLabelingOutput(diet_labels=[])
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@app.post("/extract-ingredients-and-label-diets", response_model=ExtractAndLabel)
async def extract_ingredients_label_diets(input_data: IngredientExtractionInput):
    try:
        # Step 1: Ingredient extraction with custom direct model
        extracted, ingred_cost_usd = extract_ingredients_direct(
            input_data, model_name="gpt-4.1"
        )

        # Use cached-or-LLM diet detection helper with cost tracking
        labels_output, model_cost_usd = await detect_diets(FoodLabelingInput(dish_name=extracted.dish_name, ingredients=extracted.ingredients))
        # log total cost
        logger.info(f"Total cost for diet labeling: {(model_cost_usd + ingred_cost_usd):.6f} USD")
        
        return ExtractAndLabel(
            ingredients=extracted,
            allergen_labels=AllergenLabelingOutput(allergen_labels=[]),
            diet_labels=DietLabelingOutput(diet_labels=labels_output.diet_labels)
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@app.post("/extract-ingredients-and-calculate-nutrients", response_model=ExtractAndCalculateNutrient)
async def extract_ingredients_calculate_nutrients(request: IngredientNutrientRequest):
    try:
        
        logger.info(f"Extracting ingredients and calculating nutrients for dish: {request.dish_name} , source: {request.source}, description: {request.description}, cuisine_type: {request.cuisine_type}")
        state = get_vectordb_state()
        redis_client_food = state["redis_client_food"]
        # Exclude weight so that different requested portion sizes
        # for the same dish share the same cached base result.
        request_payload = request.model_dump(exclude={"serving_size"})
        cache_key = json.dumps(request_payload, sort_keys=True)
        stored_state = redis_client_food.hgetall(cache_key)
        
        if stored_state:
            cost_usd = 0.0
            if request.serving_size.unit == "g" or request.serving_size.unit == "ml":
                inv_weight_factor = request.serving_size.value/100
                w = request.serving_size.value
                serving_size = output_serving_size(value=w, unit=request.serving_size.unit)
            elif request.serving_size.unit == "per_serve":
                w, unit, cost_usd = find_weight_per_serve(request.dish_name, model_name="gpt5-low")
                inv_weight_factor = w/100
                serving_size = output_serving_size(value=w, unit=unit)
            else:
                w, unit, cost_usd = find_weight_per_serve(request.dish_name, model_name="gpt5-low")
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
                # Convert the ingredients and nutrients back to the original amount.
                for ing in extracted.ingredients:
                    ing.amount = round(ing.amount * inv_weight_factor, 3)
                    if ing.sub_ingredients:
                        for sub_ing in ing.sub_ingredients:
                            sub_ing.amount = round(sub_ing.amount * inv_weight_factor, 3)
                        
                for nutrient in nutrients.nutrients:
                    nutrient.value = round(nutrient.value * inv_weight_factor, 3)
                
                burning_rate = round(burning_rate * inv_weight_factor, 1)
                total_cost_usd = ingred_cost_usd + cost_usd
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
        # Step 1: Ingredient extraction with custom direct model
        extracted, ingred_cost_usd = extract_ingredients_direct(
            request, model_name="gpt5-low"
        )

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
                ing.amount = round(ing.amount * weight_factor, 3)
                
                if ing.sub_ingredients:
                    for sub_ing in ing.sub_ingredients:
                        sub_ing.amount = round(sub_ing.amount * weight_factor, 3)

        
        nutrients, burning_rate = calculate_dish_nutrients(extracted.dish_name, extracted.ingredients)
        total_agent_cost = float(ingred_cost_usd or 0.0)
        
        # 2) RAG cost (embeddings + LLM inside rag_system)
        rag_cost = get_rag_cost_summary(reset=True)
        rag_total = float(rag_cost.get("rag_total_cost_usd", 0.0) or 0.0)
        total_cost_usd = total_agent_cost + rag_total

        logger.info(
            "[COST] /extract-ingredients-and-calculate-nutrients "
            f"dish={extracted.dish_name!r} "
            f"ingredient_model_cost_usd={total_agent_cost:.6f} "
            f"rag_cost={rag_cost} TOTAL={total_cost_usd:.6f} USD"
        )
        # everything will be cached per 100g of the dish.
        cached_results = {"ingredients": json.dumps(extracted.model_dump()), "total_cost_usd": str(total_cost_usd), "nutrients": json.dumps(nutrients.model_dump()), "burning_rate": str(burning_rate)}
        redis_client_food.hmset(cache_key, cached_results)
        
        # Convert the ingredients and nutrients back to the original amount.
        for ing in extracted.ingredients:
                ing.amount = round(ing.amount * inv_weight_factor, 3)
                if ing.sub_ingredients:
                    for sub_ing in ing.sub_ingredients:
                        sub_ing.amount = round(sub_ing.amount * inv_weight_factor, 3)
        
        for nutrient in nutrients.nutrients:
            nutrient.value = round(nutrient.value * inv_weight_factor, 3)
        
        burning_rate = round(burning_rate * inv_weight_factor, 1)
        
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
    
@app.post("/extract-ingredients-label-and-calculate-nutrients", response_model=ExtractAndLabelAndCalculateNutrient)
async def extract_ingredients_label_and_calculate_nutrients(request: IngredientNutrientRequest):
    try:
        # Step 1: Run ingredient extractor
        step1 = await Runner.run(
            agent,
            input=json.dumps(request.model_dump(exclude={"source"}))
        )
        extracted = IngredientExtractionOutput.model_validate(step1.final_output)

        # Step 2: Decompose composite ingredients
        cleaned = await decompose_composite_ingredients(extracted)

        # Step 3: Run food allergen labeling agent
        step2 = await Runner.run(
            allergen_labeling_agent,
            input=cleaned.model_dump_json()
        )
        allergenlabels = AllergenLabelingOutput.model_validate(step2.final_output)

        
        # Step 4: Run food diet labeling agent
        step3 = await Runner.run(
            diet_labeling_agent,
            input=cleaned.model_dump_json()
        )
        dietlabels = DietLabelingOutput.model_validate(step3.final_output)

        # Step 5: Run nutrient calculation
        nutrient_input = NutrientCalculationInput(
            dish_name=cleaned.dish_name,
            source=request.source,
            ingredients=cleaned.ingredients
        )

        step4 = await Runner.run(
            nutrient_calc_agent,
            input=nutrient_input.model_dump_json()
        )
        nutrients = NutrientOutput.model_validate(step4.final_output)

        # Step 5: Return all results
        return ExtractAndLabelAndCalculateNutrient(
            ingredients=cleaned,
            allergen_labels=allergenlabels,
            diet_labels=dietlabels,
            nutrients=nutrients
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Full pipeline failed: {str(e)}")

@app.post("/filter-ingredients", response_model=SearchFoodResponse)
async def filter_ingredients(request: SearchFoodRequest) -> SearchFoodResponse:
    """
    Find the most similar USDA food descriptions for a given free‑text query.
    Uses the precomputed search_dataset.json built from food.csv.
    """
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
        scored: List[tuple[float, str]] = []
        total = len(food_names)
        page = request.page
        page_size = request.page_size

        # Compute total number of pages over the full dataset
        total_pages = max(1, (total + page_size - 1) // page_size)

        start_idx = (page - 1) * page_size
        if start_idx >= total:
            # No items in this page; return empty result set but still report totals
            return SearchFoodResponse(
                query=query,
                results=[],
                pagable={
                    "page": page,
                    "page_size": page_size,
                    "found_elements": 0,
                    "total_elements": total,
                    "total_pages": total_pages,
                },
            )

        end_idx = min(start_idx + page_size, total)
        page_food_names = food_names[start_idx:end_idx]
        page_lowercase_food_names = lowercase_food_names[start_idx:end_idx]

        names = [
            (name, name_lower)
            for name, name_lower in zip(page_food_names, page_lowercase_food_names)
            if q_lower in name_lower
        ]

        for (name, name_lower) in names:
            # Base similarity score
            score = _string_similarity(q_lower, name_lower)
            scored.append((score, name))

        # Take top_k by similarity
        scored.sort(key=lambda x: x[0], reverse=True)
        if request.top_k < len(scored):
            top = scored[: request.top_k]
        else:
            top = scored

        results: List[FoodSearchResult] = []
        for score, name in top:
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
                "found_elements": len(scored),
                "total_elements": total,
                "total_pages": total_pages,
            },
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"/search-food failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
