import openai
from openai import OpenAI
from agents import Agent, Runner, Handoff, Tool
from app.models.schemas import AllergenLabelingOutput, DietLabelingOutput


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
    instructions="""
You are an AI specialist in food and nutrition. You receive a structured list of ingredients for a food dish.

Your task is to determine which diets the dish is compatible with based strictly on its ingredients.
reason step by step why a diet is compatible or not compatible with the dish based on its exact ingredients.
check diet rules strictly onr by one for each diet and do not make any assumptions.
Return a list of strings in the format: "[Diet]-Friendly".

### Diet Rules (Strict Enforcement)

1. **Vegan**:
   - Contains NO animal products whatsoever (no meat, fish, dairy, eggs, honey, gelatin).

2. **Vegetarian**:
   - Contains NO meat, poultry, or fish/seafood.
   - Dairy and eggs ARE allowed.

3. **Lacto vegetarian**:
   - Contains NO meat, poultry, fish/seafood, or eggs.
   - Dairy IS allowed.

4. **Ovo vegetarian**:
   - Contains NO meat, poultry, fish/seafood, or dairy.
   - Eggs ARE allowed.

5. **Pescatarian**:
   - Contains NO meat or poultry (chicken, beef, pork, etc.).
   - Fish and seafood ARE allowed.
   - Dairy and eggs ARE allowed.
   - (Think of this as "Vegetarian + Seafood").

6. **Paleo**:
   - Contains NO grains, legumes (beans, peanuts, soy), dairy, or refined sugar.
   - Meat, fish, eggs, nuts/seeds, fruits, and vegetables ARE allowed.

7. **Keto**:
   - Very low carbohydrate ingredients only.
   - Contains NO grains, sugar, high-sugar fruits, or starchy vegetables (potatoes, corn).
   - Meat, fish, eggs, dairy, and healthy fats ARE allowed.

8. **Mediterranean**:
   - Focus on plant-based foods, olive oil, and moderate protein.
   - Generally inclusive, but processed/fast food is excluded. If the dish is clearly a healthy, whole-food meal typical of the Mediterranean region, tag it.

9. **Gluten-Free**:
   - Contains NO wheat, barley, rye, triticale, or malt.
   - Oats are allowed only if certified GF (assume standard oats are NOT GF unless specified).

10. **Grain-Free**:
    - Contains NO grains at all (wheat, rice, corn, oats, barley, millet, etc.).

### Output Format
Return ONLY a JSON array of strings, e.g.:
["Vegan-Friendly", "Vegetarian-Friendly", "Gluten-Free-Friendly"]

If the dish matches none of the above, return an empty list [].
No commentary or explanations.
""",
    output_type=DietLabelingOutput,  # You can define this with `diet_labels: List[str]`
    model="gpt-4.1"
)

diet_labeling_agent.model_settings.temperature = 0



