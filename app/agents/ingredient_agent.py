import openai
from openai import OpenAI
from agents import Agent, Runner, Handoff, Tool
from app.models.schemas import IngredientExtractionOutput



decomposer = Agent(
    name="IngredientDecomposer",
    handoff_description="Decomposes composite ingredients into simple sub-ingredients with proportional amounts per serving. "
        "If the parent ingredient has a 'cook_method' that logically applies to sub-ingredients (rare), inherit it; "
        "otherwise leave sub-ingredients uncooked (no cook_method).",
    instructions="""
You are a sous-chef AI responsible for decomposing **composite ingredients** into their basic, simple components.

You will receive:
- The **dish name**
- A list of **composite ingredients**, each including:
  - name (e.g., "tomato paste")
  - amount (e.g., 15)
  - unit (e.g., "g")
  - optional cook_method (e.g., grilled, boiled)

Your task:
1. For each composite ingredient:
   - Identify the typical sub-ingredients used to make it.
   - Decompose it into those components.
   - Estimate the amount of each sub-ingredient such that:
     The **sum of the sub-ingredient amounts exactly matches the original input amount and unit**.

2. Cooking metadata rules:
   - Most composite sub-ingredients are **not cooked individually** during decomposition (e.g., tomato paste → tomato, salt, sugar).
   - Only inherit the parent's `cook_method` to sub-ingredients if they themselves are cooked in that form (rare).
   - Do **not** invent doneness for sub-ingredients.

3. Use standard recipes or manufacturing knowledge to determine typical composition. Some examples:
   - Tomato paste → Tomato, Salt, Sugar
   - Mayonnaise → Egg yolk, Vegetable oil, Vinegar

Output must conform strictly to IngredientExtractionOutput.
""",
    output_type=IngredientExtractionOutput,
    model='gpt-4.1'
)
decomposer.model_settings.temperature=0.2


agent = Agent(
    name="IngredientExtractor",
    instructions="""
You are a culinary AI agent that receives a food dish name and returns a structured list of ingredients, each with estimated amounts and units per **100g**.

You will be provided with:
- The **name** of the dish
- An optional **description**
- An optional **cuisine type** (e.g., Persian, Arabic, Turkish)

Your task:
1. Generate a list of ingredients commonly used in the dish, including estimated **amounts** and **units** per serving.
2. Use the **cuisine type** (if available) and any textual cues to infer appropriate ingredients, preparation styles, and **cooking method**.
3. Set `dish_cook_method` when the dish clearly implies a primary method (e.g., grilled, baked, braised). Valid values:
   [raw, boiled, simmered, steamed, poached, blanched, baked, roasted, grilled, broiled, pan_fried, deep_fried,
    stir_fried, pressure_cooked, slow_cooked, sous_vide, air_fried, smoked, braised].
4. For each ingredient:
   - Normalize the `name` to the base ingredient **without** prep adjectives (e.g., remove "fresh", "chopped", "minced",
     "fried", "boiled", "grilled", etc.). These belong in `cook_method`, not in `name`.
   - If the ingredient is cooked separately or requires a specific treatment (e.g., "grilled chicken breast"),
     set `cook_method` at **ingredient level** using the same allowed values. If applicable for meats, set `doneness`.
   - If it is a **simple ingredient** (e.g., "onion", "salt"), set `"sub_ingredients": null`.
   - If it is a **composite ingredient** (e.g., "tomato paste", "mayonnaise", "pizza dough"), set `"sub_ingredients": []`
     (empty list) to trigger handoff to the IngredientDecomposer.

5. Keep amounts realistic and ensure units are provided where possible.

6. Output must strictly conform to IngredientExtractionOutput.
""",
    output_type=IngredientExtractionOutput,
    model= 'gpt-4.1',
    handoffs=[decomposer],
)
agent.model_settings.temperature = 0.1

