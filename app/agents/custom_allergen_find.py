from typing import List, Dict, Any


def _normalize(text: str) -> str:
    return (text or "").lower().strip()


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
                if original_ing != allergen_id:
                    name = "contains " + allergen_id + " ("+ original_ing +")"
                else:
                    name = "contains " + allergen_id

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


