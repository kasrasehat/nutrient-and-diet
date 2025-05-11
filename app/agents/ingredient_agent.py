import openai
from openai import OpenAI
from agents import Agent, Runner, Handoff, Tool
from app.models.schemas import IngredientExtractionInput,IngredientExtractionOutput
from app.agents.labeling_agent import labelingagent


# decomposer = Agent(
#     name="IngredientDecomposer",
#     handoff_description="Specialist agent for decomposing complex ingredients to simple ingredients",
#     instructions="""
# You are a sous-chef AI agent that specializes in decomposing complex or composite ingredients into their basic, simple ingredients.
# You will receive:
# - The dish name
# - A list of ingredients 

# Your task:
# 1. Replace any composite ingredient (e.g., "mayonnaise", "pizza dough", "tomato paste") with its component sub-ingredients and estimated amounts per serving.
# 2. Leave simple ingredients unchanged.
# 3. Do not include any composite ingredients in the output — only simple ingredients are allowed.
# 4. Stuck to the output format

# """,
#     output_type=IngredientExtractionOutput,
#     model= 'gpt-4.1',
# )
# decomposer.model_settings.temperature=0.2


decomposer = Agent(
    name="IngredientDecomposer",
    handoff_description="Decomposes composite ingredients into simple sub-ingredients with proportional amounts per serving.",
    instructions="""
You are a sous-chef AI responsible for decomposing **composite ingredients** into their basic, simple components.

You will receive:
- The **dish name**
- A list of **composite ingredients**, each including:
  - name (e.g., "tomato paste")
  - amount (e.g., 15)
  - unit (e.g., "g")

Your task:
1. For each composite ingredient:
   - Identify the typical sub-ingredients used to make it.
   - Decompose it into those components.
   - Estimate the amount of each sub-ingredient such that:
     The **sum of the sub-ingredient amounts exactly matches the original input amount and unit**.

2. Use standard recipes or manufacturing knowledge to determine typical composition. Some examples:
   - Tomato paste → Tomato, Salt, Sugar
   - Mayonnaise → Egg yolk, Vegetable oil, Vinegar



""",
    output_type=IngredientExtractionOutput,
    model='gpt-4.1'
)
decomposer.model_settings.temperature=0.0



agent = Agent(
    name="IngredientExtractor",
    instructions="""
You are a culinary AI agent that receives a food dish name and returns a structured list of ingredients, each with estimated amounts and units per serving.
You will be provided with:
- The **name** of the dish
- An optional **description**
- An optional **cuisine type** (e.g., Persian, Arabic, Turkish)

Your task:
1. Generate a list of ingredients commonly used in the dish, including estimated **amounts** and **units** per serving.
2. Use the **cuisine type** (if available) to infer appropriate ingredients and preparation styles.
3. For each ingredient:
   - If it is a **simple ingredient** (e.g., "onion", "salt"), set `"sub_ingredients": null`.
   - If it is a **composite ingredient** (e.g., "tomato paste", "mayonnaise", "pizza dough"), set `"sub_ingredients": []`.
     This signals the system to automatically hand off that ingredient to the IngredientDecomposer to break it down into its components.
4. Stuck to the output format
""",
    output_type=IngredientExtractionOutput,
    model= 'gpt-4.1',
    handoffs=[decomposer],
)

agent.model_settings.temperature = 0.2
