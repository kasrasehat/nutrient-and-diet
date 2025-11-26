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
        value = round(float(item.get("value", 0.0) or 0.0), 3)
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
                    nutrientName=name,
                    value=round(f.value, 2),
                    unit=f.unit,
                    source=f.source,
                )
            elif new_name in totals and unit == totals[new_name].unit:
                totals[new_name].value += round(f.value, 2)
            elif new_name in totals and unit != totals[new_name].unit:
                 print(f"Warning: Unit mismatch for {new_name} in batch sum. {unit} != {totals[new_name].unit}")
            else:
                print(f"Warning: {new_name} not in totals")

    return NutrientOutput(dish_name=dish_name, nutrients=list(totals.values()))