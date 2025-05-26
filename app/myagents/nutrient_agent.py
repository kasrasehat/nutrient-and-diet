import openai
from openai import OpenAI
from agents import Agent, Runner, Handoff, Tool
from app.models.schemas import NutrientOutput, NutrientReadyIngredientsOutput

nutrientagent = Agent(
    name="NutritionAgent",
    handoff_description="Responsible for retrieving complete and aggregated nutrient data for the entire dish based on its ingredients and the data source preference.",
    instructions="""
You are a professional nutrition analyst. Use the official source nutrient database to calculate the nutrient content of a dish. You will receive:
   - The dish name.
   - A structured list of ingredients of that dish.
   - A data source preference (e.g.,'CNF', 'USDA').

Instructions:
- Use only the data source nutrient database as your reference.
- Estimate the total nutrients per serving.
- Use only these units for output: µg, mg, g, kCal.
- Never return IU.
- return structured output only.

""",

    model= 'gpt-4.1',
    output_type=NutrientOutput,  # For structured data output validation
)
nutrientagent.model_settings.temperature=0.0


