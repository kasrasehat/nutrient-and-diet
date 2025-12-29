from typing import List, Dict, Any
import re


def _normalize(text: str) -> str:
    return (text or "").lower().strip()


def _sanitize_allergen_id(allergen_id: str) -> str:
    """
    Remove cook-method words (see CookMethodEnum in app.models.schemas) from an allergen id.

    Also removes separators around those words by re-tokenizing on common separators like
    '_', ',', spaces, and '-'.

    Examples:
      - "milk_boiled" -> "milk"
      - "deep_fried_tree_nut" -> "tree_nut"
      - "milk,boiled" -> "milk"
    """
    original = (allergen_id or "").strip()
    if not original:
        return original

    # Prefer importing the canonical list from schemas, but keep this agent resilient
    # (schemas.py pulls in pydantic and other app dependencies).
    try:
        from app.models.schemas import CookMethodEnum  # type: ignore

        cook_methods = {m.value for m in CookMethodEnum}  # e.g. "deep_fried"
    except Exception:
        cook_methods = {
            "raw",
            "boiled",
            "simmered",
            "steamed",
            "poached",
            "blanched",
            "baked",
            "roasted",
            "grilled",
            "broiled",
            "pan_fried",
            "deep_fried",
            "stir_fried",
            "pressure_cooked",
            "slow_cooked",
            "sous_vide",
            "air_fried",
            "smoked",
            "braised",
        }

    # Split allergen_id into tokens and remove any cook-method token sequences.
    # This correctly handles "pan_fried" as ["pan", "fried"] etc.
    tokens = [t for t in re.split(r"[,_\s\-]+", original.lower()) if t]
    if not tokens:
        return original

    method_parts = sorted(
        {tuple(m.split("_")) for m in cook_methods if m},
        key=len,
        reverse=True,
    )

    kept: List[str] = []
    i = 0
    while i < len(tokens):
        matched = False
        for parts in method_parts:
            if parts and tokens[i : i + len(parts)] == list(parts):
                i += len(parts)
                matched = True
                break
        if not matched:
            kept.append(tokens[i])
            i += 1

    sanitized = "_".join(kept).strip("_")
    return sanitized or original


ALLERGEN_KEYWORDS: Dict[str, List[str]] = {
    "gluten": [
        "wheat",
        "spelt",
        "semolina",
        "flour",
        "bread",
        "pasta",
        "noodle",
        "couscous",
        "breadcrumbs",
        "batter",
        "cracker",
        "biscuit",
        "cake",
    ],
    "milk": [
        "milk",
        "cream",
        "butter",
        "ghee",
        "cheese",
        "yogurt",
        "kefir",
        "whey",
        "casein",
        "mascarpone",
        "mozzarella",
        "parmesan",
    ],
    "egg": [
        "egg",
        "yolk",
        "albumen",
        "mayonnaise",
        "mayo",
        "aioli",
        "meringue",
    ],
    "fish": [
        "fish",
        "salmon",
        "tuna",
        "cod",
        "haddock",
        "anchovy",
        "sardine",
        "trout",
        "seabass",
        "fish sauce",
        "surimi",
    ],
    "shellfish": [
        "shrimp",
        "prawn",
        "crab",
        "lobster",
        "scampi",
        "langoustine",
        "clam",
        "mussel",
        "oyster",
        "squid",
        "octopus",
        "seafood mix",
    ],
    "peanut": [
        "peanut",
        "groundnut",
        "satay",
        "peanut butter",
    ],
    "tree_nut": [
        "almond",
        "walnut",
        "hazelnut",
        "cashew",
        "pistachio",
        "pecan",
        "macadamia",
        "brazil nut",
        "pine nut",
        "praline",
        "marzipan",
    ],
    "soy": [
        "soy",
        "soya",
        "tofu",
        "tempeh",
        "edamame",
        "miso",
        "soy sauce",
        "shoyu",
        "tamari",
        "tvp",
        "soy protein",
    ],
    "sesame": [
        "sesame",
        "tahini",
        "hummus",
    ],
    "celery": [
        "celery",
        "celeriac",
        "celery salt",
    ],
    "mustard": [
        "mustard",
        "dijon",
        "wholegrain mustard",
    ],
    "sulfites": [
        "sulfite",
        "sulphite",
        "sulfur dioxide",
        "preservative e220",
        "preservative e221",
        "preservative e222",
        "preservative e223",
        "preservative e224",
        "preservative e226",
        "preservative e227",
        "preservative e228",
    ],
    "nightshade": [
        "eggplant",
        "aubergine",
        "tomato",
        "cherry tomato",
        "sun-dried tomato",
        "bell pepper",
        "capsicum",
        "chili",
        "chilli",
        "paprika",
        "potato",
    ],
}



def detect_allergens(
    ingredients: List[str],
    allergen_keywords: Dict[str, List[str]] = ALLERGEN_KEYWORDS,
) -> Dict[str, Any]:
    """
    Simple rule-based allergen detector.

    ingredients: list of ingredient strings, e.g. ["shrimp", "parmesan cheese", "cream"]
    returns: {
        "allergens": ["milk", "shellfish"],
        "details": [
            {"allergen": "shellfish", "ingredient": "shrimp"},
            {"allergen": "milk", "ingredient": "parmesan cheese"},
            {"allergen": "milk", "ingredient": "cream"}
        ]
    }
    """
    detected_allergens = set()
    details = []

    # normalize ingredients once
    normalized_ingredients = [
        (ing, _normalize(ing)) for ing in ingredients if ing
    ]

    for allergen_id, keywords in allergen_keywords.items():
        # build a small list of normalized keywords
        norm_keywords = [_normalize(k) for k in keywords]

        for original_ing, ing_norm in normalized_ingredients:
            # Check if any keyword word exists in the ingredient
            keyword_found = any(keyword in ing_norm for keyword in norm_keywords)

            # Check if ingredient contains negation words (free, no, without, etc.)
            negation_words = ["free", "no", "without", "zero", "none", "0", "n0"]
            has_negation = any(neg_word in ing_norm for neg_word in negation_words)

            if ing_norm in norm_keywords or (keyword_found and not has_negation):
                sanitized_original_ing = _sanitize_allergen_id(original_ing)
                if sanitized_original_ing != allergen_id:
                    name = "Contains_" + allergen_id + " (" + sanitized_original_ing + ")"
                else:
                    name = "Contains_" + sanitized_original_ing

                if name not in detected_allergens:
                    detected_allergens.add(name)
                    details.append(
                        {
                            "allergen": allergen_id,
                            "ingredient": original_ing,
                        }
                    )
                

    return {
        "allergens": sorted(detected_allergens),
        "details": details,
    }


