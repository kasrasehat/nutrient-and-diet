from fastapi import FastAPI, HTTPException
import openai
import os
from openai import OpenAI
from agents import Agent, Runner, Handoff, Tool
from app.models.schemas import IngredientExtractionInput, IngredientExtractionOutput, NutrientOutput, NutrientCalculationInput, IngredientNutrientRequest, FoodLabelingInput, FoodLabelingOutput, ExtractAndCalculateNutrient, ExtractAndLabel, ExtractAndLabelAndCalculateNutrient
from app.agents.ingredient_agent import agent, decomposer
from app.agents.nutrient_agent import nutrientagent
from app.agents.labeling_agent import labelingagent
import json


OPENAI_API_KEY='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'
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
from agents import set_tracing_export_api_key
set_tracing_export_api_key(OPENAI_API_KEY)

app = FastAPI(title="IntRest AI Microservice")


    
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

@app.post("/extract-ingredients", response_model=IngredientExtractionOutput)
async def extract_and_clean_ingredients(input_data: IngredientExtractionInput):
    try:
        # Step 1: Run the ingredient extractor agent
        extraction_result = await Runner.run(
            agent,
            input=json.dumps(input_data.model_dump())
        )
        extracted = IngredientExtractionOutput.model_validate(extraction_result.final_output)

        simple_ingredients = []
        composite_ingredients = []

        # Step 2: Separate simple vs composite ingredients
        for ing in extracted.ingredients:
            if ing.sub_ingredients == []:
                composite_ingredients.append(ing)
            else:
                simple_ingredients.append(ing)

        # Step 3: If no composites, return as-is
        if not composite_ingredients:
            return extracted

        # Step 4: Prepare decomposer input
        decomposer_input = {
            "dish_name": extracted.dish_name,
            "ingredients": [
                ing.model_dump(exclude={"sub_ingredients"}) for ing in composite_ingredients
            ]
        }

        # Step 5: Run the decomposer
        decomposition_result = await Runner.run(
            decomposer,
            input=json.dumps(decomposer_input)
        )

        decomposed = IngredientExtractionOutput.model_validate(decomposition_result.final_output)

        # Step 6: Combine simple and decomposed ingredients
        all_ingredients = simple_ingredients + decomposed.ingredients

        return IngredientExtractionOutput(
            dish_name=extracted.dish_name,
            ingredients=all_ingredients
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Extraction or decomposition failed: {str(e)}")

    

@app.post("/calculate-nutrients", response_model=NutrientOutput)
async def calculate_nutrients(input_data: NutrientCalculationInput):
    try:
        result = await Runner.run(
            nutrientagent,
            input=input_data.model_dump_json()  
        )
        # Step 2: Validate the agent's output against the expected model
        validated = NutrientOutput.model_validate(result.final_output)

        # Step 3: Return the validated model (FastAPI will serialize it)
        return validated


    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


    
@app.post("/generate-labels",response_model=FoodLabelingOutput)
async def generate_labels(input_data: FoodLabelingInput):
    try:
        result = await Runner.run(
            labelingagent,
            input=input_data.model_dump_json() 
        )
         # Validate the agent output
        validated_output = FoodLabelingOutput.model_validate(result.final_output)

        # Return the structured output (FastAPI will handle serialization)
        return validated_output
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



@app.post("/extract-and-label", response_model=ExtractAndLabel)
async def extract_and_label(input_data: IngredientExtractionInput):
    try:
        # Step 1: Ingredient extraction
        step1 = await Runner.run(
            agent,
            input=json.dumps(input_data.model_dump())
        )
        extracted = IngredientExtractionOutput.model_validate(step1.final_output)

        # Step 2: Decompose any composite ingredients
        cleaned = await decompose_composite_ingredients(extracted)

        # Step 3: Run labeling agent
        step2 = await Runner.run(
            labelingagent,
            input=cleaned.model_dump_json()
        )
        labels = FoodLabelingOutput.model_validate(step2.final_output)

        # Step 4: Return both ingredients and labels
        return ExtractAndLabel(
            ingredients=cleaned,
            labels=labels
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@app.post("/extract-and-calculate-nutrients", response_model=ExtractAndCalculateNutrient)
async def extract_and_calculate_nutrients(request: IngredientNutrientRequest):
    try:
        # Step 1: Ingredient extraction
        step1 = await Runner.run(
            agent,
            input=json.dumps(request.model_dump(exclude={"source"}))
        )
        extracted = IngredientExtractionOutput.model_validate(step1.final_output)

        # Step 2: Decompose any composite ingredients
        flattened_ingredients = await decompose_composite_ingredients(extracted)

        # Step 3: Nutrient calculation
        nutrient_input = NutrientCalculationInput(
            dish_name=flattened_ingredients.dish_name,
            source=request.source,
            ingredients=flattened_ingredients.ingredients
        )

        step3 = await Runner.run(
            nutrientagent,
            input=nutrient_input.model_dump_json()
        )

        nutrients = NutrientOutput.model_validate(step3.final_output)

        return ExtractAndCalculateNutrient(
            ingredients=flattened_ingredients,
            nutrients=nutrients
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@app.post("/extract-ingredients-label-and-calculate-nutrients", response_model=ExtractAndLabelAndCalculateNutrient)
async def extract_label_and_calculate_nutrients(request: IngredientNutrientRequest):
    try:
        # Step 1: Run ingredient extractor
        step1 = await Runner.run(
            agent,
            input=json.dumps(request.model_dump(exclude={"source"}))
        )
        extracted = IngredientExtractionOutput.model_validate(step1.final_output)

        # Step 2: Decompose composite ingredients
        cleaned = await decompose_composite_ingredients(extracted)

        # Step 3: Run food labeling agent
        step2 = await Runner.run(
            labelingagent,
            input=cleaned.model_dump_json()
        )
        labels = FoodLabelingOutput.model_validate(step2.final_output)

        # Step 4: Run nutrient calculation
        nutrient_input = NutrientCalculationInput(
            dish_name=cleaned.dish_name,
            source=request.source,
            ingredients=cleaned.ingredients
        )

        step3 = await Runner.run(
            nutrientagent,
            input=nutrient_input.model_dump_json()
        )
        nutrients = NutrientOutput.model_validate(step3.final_output)

        # Step 5: Return all results
        return ExtractAndLabelAndCalculateNutrient(
            ingredients=cleaned,
            labels=labels,
            nutrients=nutrients
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Full pipeline failed: {str(e)}")



@app.get("/health")
def health_check():
    return {"status": "healthy"}
