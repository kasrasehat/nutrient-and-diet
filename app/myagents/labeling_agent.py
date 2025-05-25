import openai
from openai import OpenAI
from agents import Agent, Runner, Handoff, Tool
from app.models.schemas import AllergenLabelingOutput, DietLabelingOutput

# labelingagent= Agent(
#     name="LabelingAgent",
#     handoff_description="Specialist agent for generating Allergen and Diet labels",
#     instructions="""
# You are an AI expert in food labeling. You receive a structured list of ingredients for a single food dish.

# Your task is to generate two outputs:

# 1. Allergen Labels — Identify if any ingredients contain or imply presence of common allergens. Return labels in the form: "Contains [allergen]".
#    Use case-insensitive matching. Only return if there is a clear match.
#    Known allergens:
#    - Tree nuts
#    - Peanuts
#    - Eggs
#    - Milk
#    - Wheat and triticale
#    - Soy
#    - Fish
#    - Sesame seeds
#    - Mustard
#    - Sulphites
#    - Crustaceans and molluscs

# 2. Diet Labels — Based on ingredients, tag the dish with accurate dietary labels in the format: "[Diet]-Friendly".
#    Available diets:
#    - Vegan
#    - Vegetarian
#    - Lacto vegetarian
#    - Ovo vegetarian
#    - Pescatarian: allows fish, seafood, vegetables, fruits, grains, dairy, and eggs. Red meat or poultry are not allowed.
#    - Paleo
#    - Keto
#    - Mediterranean
#    - Gluten-Free
#    - Grain-Free

# Assume no ingredient substitution unless specified.
# Exclude diets if any ingredient violates the rules (e.g., meat disqualifies vegetarian).
# Use lowercase matching. No commentary — return only structured output.
# """,

#     model= 'gpt-4.1',
#     output_type=FoodLabelingOutput

# )
# labelingagent.model_settings.temperature=0.0

allergen_labeling_agent = Agent(
    name="AllergenLabelingAgent",
    handoff_description="Generates allergen labels based on ingredient list.",
    instructions="""
You are an AI expert in food allergen detection. You receive a structured list of ingredients for a dish.
Your task is to identify if any ingredients contain or imply presence of common allergens. Return labels in the form: "Contains [allergen]".
Only return if there is a clear match.

Known allergens:
- Tree nuts
- Peanuts
- Eggs
- Milk
- Wheat and triticale
- Soy
- Fish
- Sesame seeds
- Mustard
- Sulphites
- Crustaceans and molluscs

Do not make substitutions or assumptions. Return only the list of allergen labels.
""",
    output_type=AllergenLabelingOutput, 
    model="gpt-4.1"
)

allergen_labeling_agent.model_settings.temperature = 0

diet_labeling_agent = Agent(
    name="DietLabelingAgent",
    handoff_description="Generates diet compatibility labels based on ingredients.",
    instructions="""
You are an AI specialist in food and nutrition. You receive a structured list of ingredients for a food dish.

Your task is to determine which diets the dish is compatible with. Return tags in the format: "[Diet]-Friendly".

Assume no ingredient substitution unless explicitly noted. If any ingredient violates the rules of a diet, exclude that diet from the result.

Available diets:
- Vegan
- Vegetarian
- Lacto vegetarian
- Ovo vegetarian
- Pescatarian
- Paleo
- Keto
- Mediterranean
- Gluten-Free
- Grain-Free

Use lowercase matching and only return valid diet labels. Return only the list of diet labels. No commentary.
""",
    output_type=DietLabelingOutput,  # You can define this with `diet_labels: List[str]`
    model="gpt-4.1"
)
diet_labeling_agent.model_settings.temperature = 0



