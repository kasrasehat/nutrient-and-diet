from fastapi import FastAPI, HTTPException
import openai
import os
from openai import OpenAI
from agents import Agent, Runner, Handoff, Tool
from app.models.schemas import IngredientRequest, IngredientExtractionOutput, LabelRequest, Label
from app.agents.ingredient_agent import agent
from app.agents.labeling_agent import labelingagent
OPENAI_API_KEY=''
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
from agents import set_tracing_export_api_key
set_tracing_export_api_key(OPENAI_API_KEY)

app = FastAPI(title="IntRest AI Microservice")


@app.post("/ingredients", response_model=IngredientExtractionOutput)
async def get_ingredients(request: IngredientRequest):
    try:
        prompt = f"Dish: {request.dish_name}\n"
        if request.cuisine:
            prompt += f"Cuisine: {request.cuisine}\n"
        if request.description:
            prompt += f"{request.description}\n"

        result = await Runner.run(agent, input=prompt)
        return result.final_output.model_dump()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/labels", response_model=Label)
async def get_labels(request: LabelRequest):
    try:
        prompt = f"Ingredients: {request.ingredients}"

        result = await Runner.run(labelingagent, input=prompt)
        return {
            "allergen_labels": result.final_output.allergen_labels,
            "diet_labels": result.final_output.diet_labels,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingredients-with-labels")
async def get_ingredients_with_labels(request: IngredientRequest):
    try:
        prompt = f"Dish: {request.dish_name}\n"
        if request.cuisine:
            prompt += f"Cuisine: {request.cuisine}\n"
        if request.description:
            prompt += f"{request.description}\n"

        # Step 1: Run Ingredient Agent
        ingredient_result = await Runner.run(agent, input=prompt)
        ingredients = ingredient_result.final_output.model_dump_json(indent=2)

        # Step 2: Run Labeling Agent
        label_result = await Runner.run(labelingagent, input=ingredients)

        return {
            "dish_name": ingredient_result.final_output.dish_name,
            "ingredients": ingredient_result.final_output.ingredients,
            "allergen_labels": label_result.final_output.allergen_labels,
            "diet_labels": label_result.final_output.diet_labels,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))