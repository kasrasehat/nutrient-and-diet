from fastapi import FastAPI, HTTPException
import openai
import os
from openai import OpenAI
from agents import Agent, Runner, Handoff, Tool
from app.models.schemas import Ingredient, IngredientExtractionInput, NutrientCalculationInput, IngredientNutrientRequest, FoodLabelingInput, LabelingOutput
from app.agents.ingredient_agent import agent
from app.agents.nutrient_agent import nutrientagent
from app.agents.labeling_agent import labelingagent
import json

OPENAI_API_KEY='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'
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
from agents import set_tracing_export_api_key
set_tracing_export_api_key(OPENAI_API_KEY)

app = FastAPI(title="IntRest AI Microservice")


    
@app.post("/extract-ingredients")
async def extract_ingredients(input_data: IngredientExtractionInput):
    try:
        result = await Runner.run(
            agent,
            input=json.dumps(input_data.model_dump())  # For Pydantic v2
        )
        return result.final_output.model_dump()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    

@app.post("/calculate-nutrients")
async def calculate_nutrients(input_data: NutrientCalculationInput):
    try:
        result = await Runner.run(
            nutrientagent,
            input=input_data.model_dump_json()  # for Pydantic v2
        )
        return result.final_output.model_dump()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


    
@app.post("/generate-labels")
async def generate_labels(input_data: FoodLabelingInput):
    try:
        result = await Runner.run(
            labelingagent,
            input=input_data.model_dump_json()  # Use model_dump() for Pydantic v2
        )
        return result.final_output.model_dump()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



@app.post("/extract-and-label", response_model=LabelingOutput)
async def extract_and_label(input_data: IngredientExtractionInput):
    try:
        # Step 1: Ingredient extraction
        step1 = await Runner.run(
            agent,
            input=json.dumps(input_data.model_dump())
        )
        ingredient_data = step1.final_output
        print("type of ingredients:", type(ingredient_data.ingredients))
        print("type of each ingredient:", type(ingredient_data.ingredients[0]))

        # Step 2: Run labeling agent using ingredients
        # labeling_input = {
        #     "dish_name": ingredient_data.dish_name,
        #     "ingredients": ingredient_data.ingredients  
        # }

        step2 = await Runner.run(
            labelingagent,
            input=ingredient_data.model_dump_json()
        )

        return step2.final_output.model_dump()

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@app.post("/extract-and-calculate-nutrients")
async def extract_and_calculate_nutrients(request: IngredientNutrientRequest):
    try:
        # Step 1: Ingredient extraction
        step1 = await Runner.run(
            agent,
            input=json.dumps(request.model_dump(exclude={"source"}))
        )
        ingredient_data = step1.final_output  # Pydantic model


        # ✅ Step 2: Create nutrient agent input
        nutrient_input = NutrientCalculationInput(
            dish_name=ingredient_data.dish_name,
            source=request.source,
            ingredients=ingredient_data.ingredients
        )

        step2 = await Runner.run(
            nutrientagent,
            input=nutrient_input.model_dump_json()
        )

        return step2.final_output.model_dump()

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
