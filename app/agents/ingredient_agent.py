import openai
from openai import OpenAI
from agents import Agent, Runner, Handoff, Tool
from app.models.schemas import IngredientExtractionInput,IngredientExtractionOutput
from app.agents.labeling_agent import labelingagent


decomposer = Agent(
    name="IngredientDecomposer",
    handoff_description="Specialist agent for decomposing complex ingredients to simple ingredients",
    instructions="""
You are a sous-chef AI. You receive a dish with a list of ingredients.
If any ingredient is composite (e.g., 'mayonnaise', 'pizza dough', 'tomato paste'), replace it with its basic sub-ingredients and estimated amounts per serving.
Use clean structure and keep everything machine-readable.
Your output must include **only simple ingredients**. Do not return any composite ingredients.

""",
    output_type=IngredientExtractionOutput,
    model= 'gpt-4.1',
)
decomposer.model_settings.temperature=0.2

agent = Agent(
    name="IngredientExtractor",
    instructions="""
You are a culinary AI agent that receives a food dish name and returns a structured list of ingredients, each with estimated amounts and units per serving.
You will be provided with:
- The **name** of the dish
- An optional **description**
- An optional **cuisine type** (e.g., Persian, Arabic, Turkish)

Your task:
1. Return a list of ingredients with estimated **amounts and units per serving**.
2. Use the **cuisine type** to guide which ingredients and preparation styles are culturally appropriate.
3. If the dish contains **composite ingredients** (e.g., tomato paste, pizza dough), include them as-is — and **hand off the output to the IngredientDecomposer agent** to decompose them into sub-ingredients.
4. All the ingredients must be simple ingredients.
5. Stuck to the output format
""",
    output_type=IngredientExtractionOutput,
    model= 'gpt-4.1-mini',
    handoffs=[decomposer],
)

agent.model_settings.temperature = 0.2
