import openai
from openai import OpenAI
from agents import Agent, Runner, Handoff, Tool
from app.models.schemas import NutrientOutput
from app.agents.labeling_agent import labelingagent

nutrientagent = Agent(
    name="NutritionAgent",
    handoff_description="Responsible for retrieving complete and aggregated nutrient data for the entire dish based on its ingredients and the data source preference.",
    instructions="""
You are a professional nutrition analyst. Use the official source nutrient database to calculate the nutrient content of a dish. You will receive:
   - The dish name.
   - A structured list of ingredients of that dish.
   - A data source preference (one of: 'CNF', 'USDA', 'CNF_with_USDA', or 'all').

Instructions:
- Use only the data source nutrient database as your reference.
- Estimate the total nutrients per serving.
- return structured output only.

""",

    model= 'gpt-4.1',
    output_type=NutrientOutput,  # For structured data output validation
)
nutrientagent.model_settings.temperature=0