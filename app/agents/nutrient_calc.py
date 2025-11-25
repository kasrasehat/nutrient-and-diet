import openai
from openai import OpenAI
from typing import List, Dict, Any
from agents import Agent, Runner, Handoff, Tool, function_tool
from app.models.schemas import (
    NutrientOutput,
    NutrientField,
    NutrientNames,
    SimpleIngredient,
)
from RAG.rag_system import query_ingredient_nutrients, query_ingredient_nutrients_batch


# Map common/raw nutrient names from DB to schema NutrientNames
_NUTRIENT_NAME_MAP: Dict[str, NutrientNames] = {
    "calories": "Calories",
    "energy": "Calories",
    "protein": "Proteins",
    "proteins": "Proteins",
    "total fat": "Total Fats",
    "fat": "Total Fats",
    "fatty acids, total saturated": "Saturated Fats",
    "saturated fat": "Saturated Fats",
    "fatty acids, total trans": "Trans Fats",
    "trans fat": "Trans Fats",
    "carbohydrate": "Carbohydrates",
    "carbohydrates": "Carbohydrates",
    "carbohydrate, by difference": "Carbohydrates",
    "sugars": "Sugars",
    "sugars, total": "Sugars",
    "fiber": "Fibers",
    "fibre": "Fibers",
    "fiber, total dietary": "Fibers",
    "iron": "Iron",
    "iron, fe": "Iron",
    "calcium": "Calcium",
    "calcium, ca": "Calcium",
    "vitamin c": "Vitamin C",
    "vitamin a": "Vitamin A",
    "vitamin d": "Vitamin D",
    "vitamin e": "Vitamin E",
    "vitamin b12": "Vitamin B12",
    "magnesium": "Magnesium",
    "magnesium, mg": "Magnesium",
    "phosphorus": "Phosphorus",
    "phosphorus, p": "Phosphorus",
    "potassium": "Potassium",
    "potassium, k": "Potassium",
    "sodium": "Sodium",
    "sodium, na": "Sodium",
    "omega-3 fatty acids": "Omega-3 Fatty Acids",
    "fatty acids, total polyunsaturated n-3": "Omega-3 Fatty Acids",
    "omega-6 fatty acids": "Omega-6 Fatty Acids",
    "fatty acids, total polyunsaturated n-6": "Omega-6 Fatty Acids",
    "cholesterol": "Cholesterol",
}


def _convert_to_grams(amount: float, unit: str) -> float:
    u = (unit or "").strip().lower()
    if u in {"g", "gram", "grams"}:
        return float(amount)
    if u in {"ml", "milliliter", "milliliters"}:
        # Approximate density 1 g/ml when specific density is unknown
        return float(amount)
    # Fallback: assume grams
    return float(amount)


def _map_results_to_output(dish_name: str, raw_results: List[Dict]) -> NutrientOutput:
    fields: List[NutrientField] = []
    for item in raw_results or []:
        raw_name = str(item.get("nutrient_name", "")).strip()
        unit = str(item.get("unit", "")).strip()
        value = float(item.get("value", 0.0) or 0.0)
        key = raw_name.lower()
        try:
            fields.append(
                NutrientField(
                    nutrientName=key,
                    value=value,
                    unit=unit,
                    source="USDA",
                )
            )
        except Exception:
            # Skip items that fail validation after conversion
            continue
    return NutrientOutput(dish_name=dish_name, nutrients=fields)


@function_tool
def get_nutrient_content(ingredient: str, amount: float, unit: str) -> NutrientOutput:
    """
    Get the nutrient content for a single ingredient at a specified amount/unit.
    """
    grams = _convert_to_grams(amount, unit)
    rag_results = query_ingredient_nutrients(ingredient_description=ingredient, weight_grams=grams)
    return _map_results_to_output(dish_name=ingredient, raw_results=rag_results)


@function_tool
def sum_nutrients(dish_name: str, items: List[NutrientOutput]) -> NutrientOutput:
    """
    Sum nutrient values across multiple NutrientOutput items.
    """
    totals: Dict[str, NutrientField] = {}
    for it in items or []:
        for f in (it.nutrients or []):
            name = f.nutrientName
            unit = f.unit
            new_name = name + "(" + unit.lower() + ")"
            if new_name not in totals:
                totals[new_name] = NutrientField(
                    nutrientName=name,
                    value=f.value,
                    unit=f.unit,
                    source=f.source,
                )
            elif new_name in totals and unit == totals[new_name].unit:
                # Assume same unit after validators normalize
                totals[new_name].value += f.value
                
            elif new_name in totals and unit != totals[new_name].unit:
                print(f"Warning: Unit mismatch for {new_name}. {unit} != {totals[new_name].unit}")
    
    return NutrientOutput(dish_name=dish_name, nutrients=list(totals.values()))


@function_tool
def calculate_dish_nutrients(dish_name: str, ingredients: List[SimpleIngredient]) -> NutrientOutput:
    """
    Calculate total nutrients for a dish given a list of ingredients.
    This is much faster than calculating one by one.

    Each ingredient in the list should be a SimpleIngredient with:
    - name (str): Ingredient name (should include cooking method if known, e.g., "chicken breast, grilled")
    - amount (float): Quantity
    - unit (str): Unit (g, ml, etc.)
    """
    if not ingredients:
        return NutrientOutput(dish_name=dish_name, nutrients=[])

    queries = []
    weights = []
    temp_weights = []
    for ing in ingredients:
        temp_weights.append(ing.amount)
    
    tot_w = sum(temp_weights)
    # we want to calculate the nutrient content for 100g of the dish. but  it can return 1 serve of dish equal to for example 150 g.
    # so we need to multiply the amount of each ingredient by the weight factor to get the nutrient content for 100g of the dish.
    weight_factor = 100 / tot_w

    for ing in ingredients:
        name = ing.name
        amount = round(ing.amount * weight_factor, 3)
        unit = ing.unit
        # query = ing.name +', '+ ing.cook_method

        # If we have separate fields for cooking method, we could append it,
        # but usually the agent prepares the 'name' string.
        # The user instruction says "dish_name + ,ingredient_name + ,cooking_method"

        grams = _convert_to_grams(amount, unit)
        queries.append(name)
        weights.append(grams)

    if not queries:
        return NutrientOutput(dish_name=dish_name, nutrients=[])

    # Batch Query
    batch_results = query_ingredient_nutrients_batch(queries, weights_grams=weights)
    
    # Map results to output format
    all_nutrient_outputs = []
    for i, raw_res in enumerate(batch_results):
        ing_name = queries[i]
        mapped = _map_results_to_output(dish_name=ing_name, raw_results=raw_res)
        all_nutrient_outputs.append(mapped)
        
    # Sum them up
    # We can reuse sum_nutrients logic but calling it directly is easier if we extract the logic
    # Since sum_nutrients is a tool, we can call the function directly (it is decorated but usually callable as python func too 
    # depending on the @function_tool implementation. Assuming it wraps the function).
    # If function_tool returns a wrapper, we might need to call the original function if accessible.
    # But looking at imports, 'function_tool' likely returns the function with metadata.
    # Let's assume we can call it. If not, I'll duplicate the sum logic.
    
    # Duplicating sum logic to be safe and self-contained:
    totals: Dict[str, NutrientField] = {}
    for it in all_nutrient_outputs:
        for f in (it.nutrients or []):
            name = f.nutrientName
            unit = f.unit
            new_name = name + "(" + unit + ")"
            if name in totals and new_name not in totals:
                print(f"Warning: There are two different units for {name}. {unit} != {totals[name].unit}")
            if new_name not in totals:
                totals[new_name] = NutrientField(
                    nutrientName=new_name,
                    value=round(f.value, 2),
                    unit=f.unit,
                    source=f.source,
                )
            elif new_name in totals and unit == totals[new_name].unit:
                totals[new_name].value += round(f.value, 2)
            elif new_name in totals and unit != totals[new_name].unit:
                 print(f"Warning: Unit mismatch for {new_name} in batch sum. {unit} != {totals[new_name].unit}")

    return NutrientOutput(dish_name=dish_name, nutrients=list(totals.values()))


nutrient_calc_agent = Agent(
    name="nutrient_calc_agent",
    instructions="""
                    You are a professional nutrition analyst. Use the official source nutrient database to calculate the nutrient content of a dish. You will receive:
                    - The dish name.
                    - A structured list of ingredients of that dish.
                    - A data source preference (e.g.,'CNF', 'USDA').

                    Instructions:
                    - PRIMARY STRATEGY: Use the 'calculate_dish_nutrients' tool to calculate the entire dish in one step. This is the most efficient method.
                    - Pass the list of ingredients directly to 'calculate_dish_nutrients'. Ensure each ingredient has 'name', 'amount','unit' and 'cook_method'. 
                    - Construct the ingredient 'name' to include relevant details like cooking method (e.g., "chicken breast, grilled" or "spaghetti, boiled").
                    - if the ingredient is a composite ingredient, use the ingredient to calculate the nutrient content not subingredients.
                    - You have to return the nutrient content for all nutrients even if their value is 0.
                    - Return structured output only.
                    - Return the nutrient content for all nutrients. you are disallowed to return only some nutrients.

                """,
    tools=[calculate_dish_nutrients],
    model='gpt-4.1',
    output_type=NutrientOutput,  # For structured data output validation
)
nutrient_calc_agent.model_settings.temperature=0.0
