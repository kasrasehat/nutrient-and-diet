import openai
import ast
import re
from openai import OpenAI
from typing import List, Dict, Any, Optional, Tuple
from agents import Agent, Runner, Handoff, Tool, function_tool
from app.models.schemas import (
    NutrientOutput,
    NutrientField,
    NutrientNames,
    SimpleIngredient,
)
from RAG.rag_system import query_ingredient_nutrients, query_ingredient_nutrients_batch
from logging_config import get_logger


logger = get_logger(__name__)


def _convert_to_grams(amount: float, unit: str) -> float:
    u = (unit or "").strip().lower()
    if u in {"g", "gram", "grams"}:
        return float(amount)
    if u in {"ml", "milliliter", "milliliters"}:
        # Approximate density 1 g/ml when specific density is unknown
        return float(amount)
    # Fallback: assume grams
    return float(amount)


def _normalize_nutrient_name(name: Optional[str]) -> str:
    if not name:
        return ""
    normalized = str(name).strip().lower()
    normalized = normalized.replace("_", " ").replace("-", " ")
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized


def _normalize_unit(unit: Optional[str]) -> str:
    if not unit:
        return ""
    normalized = str(unit).strip().lower()
    normalized = normalized.replace("μ", "u").replace("µ", "u")
    return normalized


_MICRONUTRIENT_NAMES = {
    "cholesterol",
    "caffeine",
    "vitamin a",
    "vitamin d",
    "vitamin e",
    "vitamin k",
    "vitamin k ",
    "vitamin k1",
    "vitamin k 1",
    "vitamin b1",
    "vitamin b 1",
    "vitamin b2",
    "vitamin b 2",
    "vitamin b3",
    "vitamin b 3",
    "vitamin b5",
    "vitamin b 5",
    "vitamin b6",
    "vitamin b 6",
    "vitamin b9",
    "vitamin b 9",
    "vitamin b12",
    "vitamin b 12",
    "vitamin b4",
    "vitamin b 4",
    "vitamin c",
    "calcium",
    "iron",
    "magnesium",
    "potassium",
    "sodium",
    "phosphorus",
    "zinc",
    "selenium",
    "copper",
    "manganese",
}


def _round_nutrient_value(
    nutrient_name: Optional[str],
    unit: Optional[str],
    value: Optional[float],
) -> Optional[float]:
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return value

    name_norm = _normalize_nutrient_name(nutrient_name)
    unit_norm = _normalize_unit(unit)

    # Fatty acids (Omega-3 / Omega-6)
    if "omega 3" in name_norm or "omega 6" in name_norm:
        return round(v, 1) if v >= 1 else round(v, 2)

    # Calories (kcal)
    if "calories" in name_norm or unit_norm in {"kcal", "kcal."}:
        return float(round(v))

    # Cholesterol & Sodium (mg)
    if name_norm in {"cholesterol", "sodium"}:
        return float(round(v)) if v >= 10 else round(v, 1)

    # Macronutrients (grams)
    if (
        "protein" in name_norm
        or "carbohydrate" in name_norm
        or "carb" in name_norm
        or "fiber" in name_norm
        or "fibre" in name_norm
        or "sugar" in name_norm
        or "fat" in name_norm
    ):
        if v >= 10:
            return float(round(v))
        return round(v, 1)

    # Micronutrients (mg / mcg)
    if name_norm in _MICRONUTRIENT_NAMES:
        if unit_norm == "mg":
            return round(v, 1)
        if unit_norm in {"mcg", "ug"}:
            return round(v, 1) if v < 1 else float(round(v))

    # Default fallback
    return round(v, 3)


def _round_ingredient_amount(amount: Optional[float], unit: Optional[str]) -> Optional[float]:
    if amount is None:
        return None
    try:
        v = float(amount)
    except (TypeError, ValueError):
        return amount

    # unit_norm = _normalize_unit(unit)
    # if unit_norm not in {"g", "ml"}:
    #     return round(v, 2)

    if v >= 100:
        return float(round(v))
    if v >= 10:
        return round(v, 1)
    if v >= 1:
        return round(v, 1)
    return round(v, 2)


def _apply_rounding_rules_to_output(
    nutrients: NutrientOutput,
    ingredients: Optional[List[SimpleIngredient]] = None,
) -> None:
    if ingredients:
        for ing in ingredients:
            ing.amount = _round_ingredient_amount(getattr(ing, "amount", None), getattr(ing, "unit", None))
            if getattr(ing, "sub_ingredients", None):
                for sub_ing in ing.sub_ingredients:
                    sub_ing.amount = _round_ingredient_amount(
                        getattr(sub_ing, "amount", None),
                        getattr(sub_ing, "unit", None),
                    )

    for nutrient in nutrients.nutrients:
        nutrient.value = _round_nutrient_value(
            nutrient.nutrientName,
            nutrient.unit,
            nutrient.value,
        )


def _map_results_to_output(dish_name: str, raw_results: List[Dict]) -> NutrientOutput:
    fields: List[NutrientField] = []
    for item in raw_results or []:
        raw_name = str(item.get("nutrient_name", "")).strip()
        unit = str(item.get("unit", "")).strip()
        try:
            raw_value = float(item.get("value", 0.0) or 0.0)
        except (TypeError, ValueError):
            raw_value = 0.0
        value = _round_nutrient_value(raw_name, unit, raw_value)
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

# ----------------------------
# 1) Your batch accumulator
# ----------------------------
def build_totals_from_batches(all_nutrient_outputs: List[Any]) -> Dict[str, NutrientField]:
    """
    Expects each item in all_nutrient_outputs to have:
      - .nutrients: List[NutrientField]-like objects with
        nutrientName, value, unit, source
    Returns:
      totals dict keyed by 'name(unit)' using ORIGINAL name and unit.
    """
    totals: Dict[str, NutrientField] = {}

    # Build priority map from rules to consolidate aliased nutrients
    priority_map = {}
    # Access CATEGORY_RULES at runtime; defined later in this module
    rules = globals().get("CATEGORY_RULES", {})
    for rule in rules.values():
        if rule.get("mode") == "priority":
            names = rule.get("names", [])
            if names:
                target = names[0]
                for n in names:
                    priority_map[(n or "").strip().lower()] = target

    for it in all_nutrient_outputs:
        # Ensure every ingredient has an Energy/Calories nutrient.
        # If missing, compute kcal from macros:
        #   Calories (kcal) = (9×fat_g) + (4×protein_g) + (4×carb_g) + (7×alcohol_g)
        # Missing components default to 0.
        nutrient_list: List[Any] = list(getattr(it, "nutrients", None) or [])

        def _to_grams(val: Any, unit: Any) -> float:
            try:
                x = float(val or 0.0)
            except (TypeError, ValueError):
                return 0.0
            u = str(unit or "").strip().lower()
            if u in {"g", "gram", "grams"}:
                return x
            if u in {"mg", "milligram", "milligrams"}:
                return x / 1000.0
            if u in {"µg", "ug", "mcg", "microgram", "micrograms"}:
                return x / 1_000_000.0
            # Non-mass units (kcal, iu, etc.) not convertible here
            return 0.0

        def _find_first_grams(names: List[str]) -> float:
            wanted = {n.strip().lower() for n in names if n}
            for nf in nutrient_list:
                n = (getattr(nf, "nutrientName", "") or "").strip().lower()
                if n in wanted:
                    return _to_grams(getattr(nf, "value", 0.0), getattr(nf, "unit", ""))
            return 0.0

        energy_names = [
            "energy",
            "energy (atwater general factors)",
            "energy (atwater specific factors)",
        ]
        has_energy = any(
            (getattr(nf, "nutrientName", "") or "").strip().lower() in set(energy_names)
            for nf in nutrient_list
        )
        if not has_energy:
            fat_g = _find_first_grams(["total lipid (fat)", "total fat (nlea)"])
            protein_g = _find_first_grams(["protein"])
            carb_g = _find_first_grams(["carbohydrate, by difference", "carbohydrates"])
            alcohol_g = _find_first_grams(["alcohol, ethyl", "alcohol"])
            kcal = (9.0 * fat_g) + (4.0 * protein_g) + (4.0 * carb_g) + (7.0 * alcohol_g)
            try:
                nutrient_list.append(
                    NutrientField(
                        nutrientName="energy",
                        value=round(float(kcal), 3),
                        unit="kCal",
                        source="USDA",
                    )
                )
            except Exception:
                # If schema validation rejects it, skip adding.
                pass

        for f in nutrient_list:
            name = f.nutrientName
            unit = f.unit
            value = f.value

            # Apply priority rule: map aliased names to the first name in the list
            # This sums them up if multiple exist
            norm_name = (name or "").strip().lower()
            if norm_name in priority_map:
                name = priority_map[norm_name]

            new_name = name + "(" + unit + ")"

            if new_name not in totals:
                totals[new_name] = NutrientField(
                    nutrientName=name,
                    value=_round_nutrient_value(name, unit, value),
                    unit=unit,
                    source=getattr(f, "source", "USDA"),
                )
            elif new_name in totals and unit == totals[new_name].unit:
                totals[new_name].value += float(_round_nutrient_value(name, unit, value) or 0.0)
            elif new_name in totals and unit != totals[new_name].unit:
                logger.warning(
                    f"Unit mismatch for {new_name} in batch sum. {unit} != {totals[new_name].unit}"
                )
            else:
                logger.warning(f"{new_name} not in totals")

    return totals


# ----------------------------
# 2) Rule engine helpers
# ----------------------------
def _norm(s: str) -> str:
    return (s or "").strip().lower()


def _unit_norm(u: str) -> str:
    u = (u or "").strip()
    # normalize common kcal spellings
    if u.lower() in {"kcal", "kcalorie", "kcals", "kcalories", "kcal"}:
        return "kcal"
    # keep case-insensitive matches elsewhere
    return u.lower()


def _index_totals(totals: Dict[str, NutrientField]) -> Dict[str, Dict[str, NutrientField]]:
    """
    Build a fast lookup:
      idx[name_lower][unit_lower] = NutrientField
    """
    idx: Dict[str, Dict[str, NutrientField]] = {}
    for _, nf in totals.items():
        n = _norm(nf.nutrientName)
        u = _unit_norm(nf.unit)
        idx.setdefault(n, {})[u] = nf
    return idx


def _get_value(idx: Dict[str, Dict[str, NutrientField]],
               name: str,
               preferred_unit: Optional[str] = None) -> Optional[NutrientField]:
    """
    Returns the NutrientField for a given name and optional unit.
    """
    n = _norm(name)
    if n not in idx:
        return None

    if preferred_unit:
        u = _unit_norm(preferred_unit)
        return idx[n].get(u)

    # if no unit preference, return any unit (stable order not guaranteed)
    # you can customize priority if needed
    return next(iter(idx[n].values()), None)


def _sum_fields(idx: Dict[str, Dict[str, NutrientField]],
                names: List[str],
                preferred_unit: Optional[str] = None) -> Optional[NutrientField]:
    """
    Sum a set of nutrient names.
    If preferred_unit is given, ONLY sums matching that unit.
    Assumes all values share the same unit when preferred_unit is provided.
    """
    total_val = 0.0
    unit = None
    source = None
    found_any = False

    for name in names:
        nf = _get_value(idx, name, preferred_unit=preferred_unit)
        if not nf:
            continue
        found_any = True
        total_val += float(nf.value)
        unit = nf.unit if unit is None else unit
        source = nf.source if source is None else source

    if not found_any:
        return None

    return NutrientField(
        nutrientName="",  # will be overwritten to category label
        value=round(total_val, 3),
        unit=unit or (preferred_unit or ""),
        source=source or "USDA",
    )


# ----------------------------
# 3) Your category rules
# ----------------------------
CATEGORY_RULES = {
    # Energy -> Calories (kcal only)
    "Calories": {
        "mode": "priority",
        "names": [
            "energy",
            "energy (atwater general factors)",
            "energy (atwater specific factors)",
        ],
        "preferred_unit": "kcal",
    },

    # Macros
    "Protein": {"mode": "pick", "name": "protein"},
    "Total Carbohydrate": {"mode": "priority", "names": ["carbohydrate, by difference", "carbohydrates"], "preferred_unit": "g"},
    
    # "Starches": {"mode": "pick", "name": "starch"},
    "Fiber": {"mode": "priority", "names": ["fiber, total dietary", "Total dietary fiber (AOAC 2011.25)"], "preferred_unit": "g"},

    # Sugars
    "Total Sugars": {"mode": "sum", "names": ["total sugars", "sugars, total"]},

    # Cholesterol
    "Cholesterol": {"mode": "pick", "name": "cholesterol"},
    
    #Caffeine
    "Caffeine": {"mode": "pick", "name": "caffeine"},

    # Fats (use your exact preferred keys)
    "Total Fat": {"mode": "priority", "names": [
                                               "total fat (nlea)",
                                               "total lipid (fat)",
                                        ],
                                        "preferred_unit": "g"},
    "Saturated Fat": {"mode": "pick", "name": "fatty acids, total saturated"},
    "Monounsaturated Fat": {"mode": "pick", "name": "fatty acids, total monounsaturated"},
    "Polyunsaturated Fat": {"mode": "pick", "name": "fatty acids, total polyunsaturated"},
    "Trans Fat": {"mode": "pick", "name": "fatty acids, total trans"},

    # Omega groups
    "Omega-3 Fatty Acids": {
        "mode": "sum",
        "names": [
            "pufa 18:3 n-3 c,c,c (ala)",
            "pufa 20:5 n-3 (epa)",
            "pufa 22:6 n-3 (dha)",
            "pufa 22:5 n-3 (dpa)",
            "pufa 20:3 n-3",
        ],
    },
    # You listed multiple sources; a single category output implies aggregation,
    # so we sum them here.
    "Omega-6 Fatty Acids": {
        "mode": "sum",
        "names": [
            "pufa 18:2 n-6 c,c",
            "pufa 18:2 n-6 c,c,c",
            "pufa 20:4",
            "pufa 20:3 n-6",
            "pufa 20:2 n-6 c,c",
        ],
    },

    # Amino acids
    # "Essential amino acids": {
    #     "mode": "sum",
    #     "names": [
    #         "histidine", "isoleucine", "leucine", "lysine",
    #         "methionine", "phenylalanine", "threonine",
    #         "tryptophan", "valine",
    #     ],
    # },
    # "Non-essential amino acids": {
    #     "mode": "sum",
    #     "names": [
    #         "alanine", "aspartic acid", "cystine", "glutamic acid",
    #         "glycine", "proline", "serine", "tyrosine",
    #     ],
    # },
    # "Amino acids": {"mode": "pick", "name": "arginine"},

    # Vitamins
    "Vitamin A": {"mode": "pick", "name": "vitamin a, iu"},
    "Vitamin B1": {"mode": "pick", "name": "thiamin"},
    "Vitamin B2": {"mode": "pick", "name": "riboflavin"},
    "Vitamin B3": {"mode": "pick", "name": "niacin"},
    "Vitamin B5": {"mode": "pick", "name": "pantothenic acid"},
    "Vitamin B6": {"mode": "pick", "name": "vitamin b-6"},
    "Vitamin B12": {"mode": "pick", "name": "vitamin b-12"},
    "Vitamin B9": {"mode": "pick", "name": "folate, total"},
    "Vitamin C": {"mode": "pick", "name": "vitamin c, total ascorbic acid"},
    "Vitamin D": {"mode": "pick", "name": "vitamin d (d2 + d3), international units"},
    "Vitamin E": {
        "mode": "sum",
        "names": [
            "vitamin e (alpha-tocopherol)",
            "vitamin e, added",
            "tocopherol, alpha",
            "tocopherol, beta",
            "tocopherol, gamma",
            "tocopherol, delta",
            "tocotrienol, alpha",
            "tocotrienol, beta",
            "tocotrienol, gamma",
            "tocotrienol, delta",
        ],
    },
    "Vitamin K": {
        "mode": "sum",
        "names": [
            "vitamin k (phylloquinone)",
            "vitamin k (dihydrophylloquinone)",
            "vitamin k (menaquinone-4)",
        ],
    },
    # "Vitamin k2": {"mode": "pick", "name": "vitamin k (menaquinone-4)"},
    # "Vitamin B4": {"mode": "sum", "names": ["choline, total", "choline, free"]},
    # "Beta-carotene": {"mode": "pick", "name": "carotene, beta"},

    # Minerals
    "Calcium": {"mode": "pick", "name": "calcium, ca"},
    "Iron": {"mode": "pick", "name": "iron, fe"},
    "Magnesium": {"mode": "pick", "name": "magnesium, mg"},
    "Potassium": {"mode": "pick", "name": "potassium, k"},
    "Sodium": {"mode": "pick", "name": "sodium, na"},
    "Zinc": {"mode": "pick", "name": "zinc, zn"},
    "Selenium": {"mode": "pick", "name": "selenium, se"},
    "Phosphorus": {"mode": "pick", "name": "phosphorus, p"},
    "Copper": {"mode": "pick", "name": "copper, cu"},
    "Manganese": {"mode": "pick", "name": "manganese, mn"},
}


# ----------------------------
# 4) Apply rules
# ----------------------------
def aggregate_to_target_categories(all_nutrient_outputs: List[Any]) -> List[NutrientField]:
    """
    Full pipeline:
      - build totals across batch
      - index totals
      - compute your target categories using your rules
    """
    totals = build_totals_from_batches(all_nutrient_outputs)
    idx = _index_totals(totals)

    results: List[NutrientField] = []

    for category, rule in CATEGORY_RULES.items():
        mode = rule["mode"]

        if mode == "pick":
            name = rule["name"]
            nf = _get_value(idx, name)
            if not nf:
                continue

            results.append(
                NutrientField(
                    nutrientName=category,
                    value=_round_nutrient_value(category, nf.unit, nf.value),
                    unit=nf.unit,
                    source=nf.source or "USDA",
                )
            )

        elif mode == "sum":
            names = rule["names"]
            preferred_unit = rule.get("preferred_unit")

            nf_sum = _sum_fields(idx, names, preferred_unit=preferred_unit)
            if not nf_sum:
                continue

            nf_sum.nutrientName = category
            nf_sum.value = _round_nutrient_value(category, nf_sum.unit, nf_sum.value)
            # If preferred_unit specified but not found in any input, unit may be empty.
            # You can enforce a default here if you want.
            results.append(nf_sum)
        elif mode == "priority":
            names = rule["names"]
            preferred_unit = rule.get("preferred_unit")
            # IMPORTANT: use idx (already built from totals) so it includes injected Energy
            # and any name canonicalization from build_totals_from_batches().
            chosen_nf: Optional[NutrientField] = None
            for cand_name in names:
                nf = _get_value(idx, cand_name, preferred_unit=preferred_unit)
                if nf:
                    chosen_nf = nf
                    break

            if not chosen_nf:
                continue

            results.append(
                NutrientField(
                    nutrientName=category,
                    value=_round_nutrient_value(category, chosen_nf.unit, chosen_nf.value),
                    unit=chosen_nf.unit or (preferred_unit or ""),
                    source=chosen_nf.source or "USDA",
                )
            )

        else:
            logger.warning(f"Unknown mode '{mode}' for category '{category}'")

    return results



def calculate_branded_food_nutrients(
    dish_name: str,
    nutrients_str: str
) -> Tuple[NutrientOutput, float]:
    """
    Parse branded food nutrients string, map to target categories,
    and calculate burning rate.
    
    Args:
        dish_name: Name of the food
        nutrients_str: String representation of nutrients list (list of dicts)
        
    Returns:
        Tuple[NutrientOutput, float]: (Formatted nutrients, Burning rate)
    """
    # 1. Parse string to list of dicts
    try:
        raw_nutrients = ast.literal_eval(nutrients_str)
        if not isinstance(raw_nutrients, list):
            # Try wrapping in list if it looks like a tuple or single dict
            if isinstance(raw_nutrients, (dict, tuple)):
                raw_nutrients = list(raw_nutrients)
            else:
                raw_nutrients = []
    except (ValueError, SyntaxError):
        # Fallback: try adding brackets if it's just comma-separated dicts
        try:
            raw_nutrients = ast.literal_eval(f"[{nutrients_str}]")
        except (ValueError, SyntaxError):
            logger.warning(f"Failed to parse nutrients string for {dish_name}")
            raw_nutrients = []

    # 2. Build index of available nutrients
    # We can reuse _index_totals logic if we convert raw dicts to NutrientFields first
    fields: List[NutrientField] = []
    for item in raw_nutrients:
        name = str(item.get("nutrient_name", "")).strip()
        unit = str(item.get("unit", "")).strip()
        try:
            val = float(item.get("value", 0.0))
        except (ValueError, TypeError):
            val = 0.0
            
        fields.append(NutrientField(
            nutrientName=name,
            value=val,
            unit=unit,
            source="USDA"
        ))

    # Ensure Energy exists; derive from macros if missing.
    # Calories (kcal) = (9×fat_g) + (4×protein_g) + (4×carb_g) + (7×alcohol_g)
    def _to_grams(val: Any, unit: Any) -> float:
        try:
            x = float(val or 0.0)
        except (TypeError, ValueError):
            return 0.0
        u = str(unit or "").strip().lower()
        if u in {"g", "gram", "grams"}:
            return x
        if u in {"mg", "milligram", "milligrams"}:
            return x / 1000.0
        if u in {"µg", "ug", "mcg", "microgram", "micrograms"}:
            return x / 1_000_000.0
        return 0.0

    def _find_first_grams(names: List[str]) -> float:
        wanted = {n.strip().lower() for n in names if n}
        for nf in fields:
            n = (getattr(nf, "nutrientName", "") or "").strip().lower()
            if n in wanted:
                return _to_grams(getattr(nf, "value", 0.0), getattr(nf, "unit", ""))
        return 0.0

    energy_names = [
        "energy",
        "energy (atwater general factors)",
        "energy (atwater specific factors)",
    ]
    has_energy = any(
        (getattr(nf, "nutrientName", "") or "").strip().lower() in set(energy_names)
        for nf in fields
    )
    if not has_energy:
        fat_g = _find_first_grams(["total lipid (fat)", "total fat (nlea)"])
        protein_g = _find_first_grams(["protein"])
        carb_g = _find_first_grams(["carbohydrate, by difference", "carbohydrates"])
        alcohol_g = _find_first_grams(["alcohol, ethyl", "alcohol"])
        kcal = (9.0 * fat_g) + (4.0 * protein_g) + (4.0 * carb_g) + (7.0 * alcohol_g)
        try:
            fields.append(
                NutrientField(
                    nutrientName="energy",
                    value=round(float(kcal), 3),
                    unit="kCal",
                    source="USDA",
                )
            )
        except Exception:
            pass
    
    # Create a "totals" dict similar to what build_totals_from_batches produces
    # Key is "name(unit)"
    totals: Dict[str, NutrientField] = {}
    for f in fields:
        new_name = f.nutrientName + "(" + f.unit + ")"
        totals[new_name] = f
        
    idx = _index_totals(totals)
    
    # 3. Apply CATEGORY_RULES
    final_nutrients: List[NutrientField] = []
    
    for category, rule in CATEGORY_RULES.items():
        mode = rule["mode"]
        
        if mode == "pick":
            name = rule["name"]
            nf = _get_value(idx, name)
            if not nf:
                continue
            final_nutrients.append(NutrientField(
                nutrientName=category,
                value=_round_nutrient_value(category, nf.unit, nf.value),
                unit=nf.unit,
                source=nf.source or "USDA",
            ))
            
        elif mode == "sum":
            names = rule["names"]
            preferred_unit = rule.get("preferred_unit")
            nf_sum = _sum_fields(idx, names, preferred_unit=preferred_unit)
            if not nf_sum:
                continue
            nf_sum.nutrientName = category
            nf_sum.value = _round_nutrient_value(category, nf_sum.unit, nf_sum.value)
            final_nutrients.append(nf_sum)
            
        elif mode == "priority":
            # For a single ingredient, priority is simple: pick the first match from 'names'
            names = rule["names"]
            preferred_unit = rule.get("preferred_unit")
            
            chosen_nf = None
            for cand_name in names:
                # Find matching field in our index
                # _get_value handles the fuzzy matching logic
                nf = _get_value(idx, cand_name)
                if not nf:
                    continue
                    
                # Check unit preference if specified
                if preferred_unit is not None:
                    if _unit_norm(nf.unit) != _unit_norm(preferred_unit):
                        continue
                
                chosen_nf = nf
                break
                
            if chosen_nf:
                final_nutrients.append(NutrientField(
                    nutrientName=category,
                    value=_round_nutrient_value(category, chosen_nf.unit, chosen_nf.value),
                    unit=chosen_nf.unit,
                    source=chosen_nf.source or "USDA",
                ))

    # 4. Calculate Burning Rate
    # Extract Calories (kcal)
    calories_nf = next(
        (n for n in final_nutrients
         if n.nutrientName == "Calories" and (n.unit or "").lower() in {"kcal", "kcalories", "kcalorie"}),
        None
    )
    consumed_energy = float(calories_nf.value) if calories_nf else 0.0

    MET = 3.5
    body_weight = 70  # kg
    burning_rate = round((
        consumed_energy * 200 / (MET * body_weight * 3.5)
        if consumed_energy > 0 else 0.0
    ), 1)

    return NutrientOutput(dish_name=dish_name, nutrients=final_nutrients), burning_rate


def calculate_dish_nutrients(dish_name: str, ingredients: List[SimpleIngredient]) -> Tuple[NutrientOutput, float]:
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
    # weight_factor = 100 / tot_w
    weight_factor = 1

    for ing in ingredients:
        name = ing.name
        amount = round(ing.amount * weight_factor, 2)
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
        
    # --- keep your existing totals-building loop above as-is if you want ---
    # (but note: totals won't be used anymore in this option)

    # 1) Build final category-level nutrients using your rules
    final_nutrients = aggregate_to_target_categories(all_nutrient_outputs)

    # 2) Extract kcal calories safely
    calories_nf = next(
        (n for n in final_nutrients
         if n.nutrientName == "Calories" and (n.unit or "").lower() in {"kcal", "kcalories", "kcalorie"}),
        None
    )
    consumed_energy = float(calories_nf.value) if calories_nf else 0.0

    # 3) Burning-rate (same formula)
    MET = 3.5
    body_weight = 70  # kg
    burning_rate = round((
        consumed_energy * 200 / (MET * body_weight * 3.5)
        if consumed_energy > 0 else 0.0
    ), 1)

    # 4) Return normalized categories instead of raw totals
    return NutrientOutput(dish_name=dish_name, nutrients=final_nutrients), burning_rate

