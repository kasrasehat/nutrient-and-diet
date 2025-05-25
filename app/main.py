from fastapi import FastAPI, HTTPException
import openai
import os
from openai import OpenAI
from agents import Agent, Runner, Handoff, Tool
from app.models.schemas import Ingredient, IngredientExtractionInput, IngredientExtractionOutput, NutrientOutput,\
IngredientDescriptionInput,NutrientReadyIngredientsOutput, NutrientCalculationInput, IngredientNutrientRequest, FoodLabelingInput, \
AllergenLabelingOutput, DietLabelingOutput, ExtractAndCalculateNutrient, ExtractAndLabel, ExtractAndLabelAndCalculateNutrient,\
IngredientFoodMatch, NutrientFoodIDResponse, SimpleIngredient , FlattenedIngredientList
from app.myagents.ingredient_agent import agent, decomposer, ingredientdescription
from app.myagents.nutrient_agent import nutrientagent
from app.myagents.nutrient_matcher import match_batch_nutrient_items
from app.myagents.labeling_agent import allergen_labeling_agent, diet_labeling_agent
from app.myagents.nutrient_matcher import match_nutrient_item
import json
import faiss
import pandas as pd
import numpy as np
from typing import List
from collections import defaultdict

OPENAI_API_KEY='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'
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
from agents import set_tracing_export_api_key
set_tracing_export_api_key(OPENAI_API_KEY)

EMBED_MODEL = "text-embedding-3-small"

app = FastAPI(title="IntRest AI Microservice")


# ----------- Load FAISS and Metadata ----------------

index = faiss.read_index("app/vector_data/index.faiss")

with open("app/vector_data/food_ids.json", "r") as f:
    food_ids = json.load(f)

df_meta = pd.read_csv("app/vector_data/cnf_food_with_embeddings.csv", usecols=["FoodID", "FoodDescription"])
foodid_to_description = dict(zip(df_meta["FoodID"], df_meta["FoodDescription"]))



# ----------- Embedding Utility ----------------
def get_embedding(text: str) -> np.ndarray:
    response = openai.Embedding.create(
        input=text,
        model=EMBED_MODEL
    )
    return np.array(response["data"][0]["embedding"], dtype=np.float32)

 # This function is used for sending only the composite ingredients to second agent for converting them to simple ingredients  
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
    
#This function is used for flattening the output of the first agent for the times we need to send them to the next agent for generating nutrient descriptions
def normalize_name(name: str) -> str:
    return name.strip().lower()

def flatten_ingredients(ingredients: List[Ingredient]) -> List[SimpleIngredient]:
    merged = defaultdict(dict)  # {ingredient_name: {unit: total_amount}}

    for ing in ingredients:
        sub_ings = ing.sub_ingredients if ing.sub_ingredients else [ing]
        for sub in sub_ings:
            name = normalize_name(sub.name)
            unit = sub.unit.strip().lower()
            amount = sub.amount

            if amount is None or unit not in ("g", "ml"):
                raise ValueError(f"Ingredient '{sub.name}' has invalid or unsupported unit: '{unit}'")

            if name in merged:
                existing_units = merged[name]
                if unit in existing_units:
                    existing_units[unit] += amount
                else:
                    raise ValueError(
                        f"Inconsistent units for ingredient '{name}': found '{list(existing_units.keys())[0]}' and '{unit}'."
                    )
            else:
                merged[name][unit] = amount

    flat_list = [
        SimpleIngredient(name=name, amount=round(amount, 2), unit=unit)
        for name, units in merged.items()
        for unit, amount in units.items()
    ]
    return flat_list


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




client = OpenAI()

#Find food ids from standard tables (such as CNF, USDA,...), full pipeline
@app.post("/find-foodids-full-pipeline", response_model=NutrientFoodIDResponse)
async def full_pipeline(request: IngredientNutrientRequest):
    try:
        # Step 1: Extract ingredients
        extraction_result = await Runner.run(
            agent,
            input=json.dumps(request.model_dump(exclude={"source"}))
        )
        extracted = IngredientExtractionOutput.model_validate(extraction_result.final_output)

        # Step 2: Decompose composite ingredients
        ingredients_output = await decompose_composite_ingredients(extracted)

        # Step 3: Flatten and merge repeated ingredients
        flat_ingredients = flatten_ingredients(ingredients_output.ingredients)
        names = [ing.name for ing in flat_ingredients]

       # Step 4: Generate descriptions
        description_input = {
            "dish_name": extracted.dish_name,
            "simple_ingredients": names
        }
        desc_result = await Runner.run(ingredientdescription, input=json.dumps(description_input))
        desc_output = NutrientReadyIngredientsOutput.model_validate(desc_result.final_output)

        # Step 5: Match embeddings
        matches = []
        for item in desc_output.nutrient_ready_ingredients:
            embedding_response = client.embeddings.create(
                input=item.nutrient_database_description,
                model= EMBED_MODEL
            )
            embedding = np.array(embedding_response.data[0].embedding).reshape(1, -1)
            _, indices = index.search(embedding, k=1)
            matched_idx = indices[0][0]
            matched_food_id = int(food_ids[matched_idx])
            matched_description = foodid_to_description.get(matched_food_id, "")

            matches.append(IngredientFoodMatch(
                ingredient=item.simple_ingredient,
                description=item.nutrient_database_description,
                matched_food_id=matched_food_id,
                matched_description=matched_description
            ))

        return NutrientFoodIDResponse(
            dish_name=extracted.dish_name,
            matches=matches
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline failed: {str(e)}")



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


    
@app.post("/generate-allergen-labels",response_model=AllergenLabelingOutput)
async def generate_allergen_labels(input_data: FoodLabelingInput):
    try:
        result = await Runner.run(
            allergen_labeling_agent,
            input=input_data.model_dump_json() 
        )
         # Validate the agent output
        validated_output = AllergenLabelingOutput.model_validate(result.final_output)

        # Return the structured output (FastAPI will handle serialization)
        return validated_output
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    
@app.post("/generate-diet-labels",response_model=DietLabelingOutput)
async def generate_diet_labels(input_data: FoodLabelingInput):
    try:
        result = await Runner.run(
            diet_labeling_agent,
            input=input_data.model_dump_json() 
        )
         # Validate the agent output
        validated_output = DietLabelingOutput.model_validate(result.final_output)

        # Return the structured output (FastAPI will handle serialization)
        return validated_output
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



@app.post("/extract-ingredients-and-label-allergens", response_model=ExtractAndLabel)
async def extract_ingredients_label_allergens(input_data: IngredientExtractionInput):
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
            allergen_labeling_agent,
            input=cleaned.model_dump_json()
        )
        labels = AllergenLabelingOutput.model_validate(step2.final_output)

        # Step 4: Return both ingredients and labels
        return ExtractAndLabel(
            ingredients=cleaned,
            allergen_labels=labels
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@app.post("/extract-ingredients-and-label-diets", response_model=ExtractAndLabel)
async def extract_ingredients_label_diets(input_data: IngredientExtractionInput):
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
            diet_labeling_agent,
            input=cleaned.model_dump_json()
        )
        labels = DietLabelingOutput.model_validate(step2.final_output)

        # Step 4: Return both ingredients and labels
        return ExtractAndLabel(
            ingredients=cleaned,
            diet_labels=labels
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@app.post("/extract-ingredients-and-calculate-nutrients", response_model=ExtractAndCalculateNutrient)
async def extract_ingredients_calculate_nutrients(request: IngredientNutrientRequest):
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
            nutrientagent,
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

