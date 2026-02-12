from pydantic import BaseModel, Field, model_validator, field_validator
from enum import Enum
from typing import Dict, List, Optional, Literal
import json
import re
from pathlib import Path
import os

EXPECTED_UNITS = {
    "Calories": "kCal",
    "Proteins": "g",
    "Total Fats": "g",
    "Saturated Fats": "g",
    "Trans Fats": "g",
    "Carbohydrates": "g",
    "Sugars": "g",
    "Fibers": "g",
    "Iron": "mg",
    "Calcium": "mg",
    "Vitamin C": "mg",
    "Vitamin A": "µg",
    "Vitamin D": "µg",
    "Vitamin E": "mg",
    "Vitamin B12":"µg",
    "Magnesium":"mg",
    "Phosphorus": "mg",
    "Potassium": "mg",
    "Sodium": "mg",
    "Omega-3 Fatty Acids": "g",
    "Omega-6 Fatty Acids": "g",
    "Cholesterol": "mg"
}


NutrientNames = Literal[
    "Calories", "Proteins", "Total Fats", "Saturated Fats", "Trans Fats",
    "Polyunsaturated Fats", "Omega-3 Fatty Acids", "Omega-6 Fatty Acids",
    "Carbohydrates", "Sugars", "Fibers", "Iron", "Calcium",
    "Vitamin C", "Vitamin A", "Vitamin D", "Vitamin E", "Vitamin B12",
    "Magnesium", "Phosphorus", "Potassium", "Sodium", "Cholesterol"
]


class Label(BaseModel):
    # dish_name: str
    allergen_labels: List[str]
    diet_labels: List[str]


class UnitEnum(str, Enum):
    gram = "g"
    miligram = "mg"
    microgram = "µg"
    milliliter = "ml"
    
    

class UnitEnum_all_units(str, Enum):
    gram = "g"
    miligram = "mg"
    microgram = "µg"
    milliliter = "ml"
    cup = "cup"
    tablespoon = "tbsp"
    teaspoon = "tsp"
    liter = "l"
    cubic_inch = "in3"
    cubic_centimeter = "cc"
    gallon = "gal"
    pint = "pint"
    fl_oz = "fl oz"
    quart = "quart"
    lb = "lb"
    oz = "oz"
    paired_cooked_w = "paired cooked w"
    paired_raw_w = "paired raw w"
    dripping_w = "dripping w"
    bar = "bar"
    bird = "bird"
    biscuit = "biscuit"
    bottle = "bottle"
    box = "box"
    breast = "breast"
    can = "can"
    chicken = "chicken"
    chop = "chop"
    cookie = "cookie"
    container = "container"
    cracker = "cracker"
    drink = "drink"
    drumstick = "drumstick"
    fillet = "fillet"
    fruit = "fruit"
    large = "large"
    leaf = "leaf"
    leg = "leg"
    link = "link"
    links = "links"
    loaf = "loaf"
    medium = "medium"
    muffin = "muffin"
    package = "package"
    packet = "packet"
    patty = "patty"
    patties = "patties"
    piece = "piece"
    pieces = "pieces"
    roast = "roast"
    sausage = "sausage"
    scoop = "scoop"
    serving = "serving"
    slice = "slice"
    slices = "slices"
    small = "small"
    stalk = "stalk"
    steak = "steak"
    stick = "stick"
    strip = "strip"
    tablet = "tablet"
    thigh = "thigh"
    unit = "unit"
    wedge = "wedge"
    orig_ckd_g = "orig ckd g"
    orig_rw_g = "orig rw g"
    medallion = "medallion"
    pie = "pie"
    wing = "wing"
    back = "back"
    olive = "olive"
    pocket = "pocket"
    order = "order"
    shrimp = "shrimp"
    each = "each"
    filet = "filet"
    plantain = "plantain"
    nugget = "nugget"
    pretzel = "pretzel"
    corndog = "corndog"
    spear = "spear"
    sandwich = "sandwich"
    tortilla = "tortilla"
    burrito = "burrito"
    taco = "taco"
    tomatoes = "tomatoes"
    chips = "chips"
    shell = "shell"
    bun = "bun"
    crust = "crust"
    sheet = "sheet"
    bag = "bag"
    bagel = "bagel"
    bowl = "bowl"
    breadstick = "breadstick"
    bulb = "bulb"
    cake = "cake"
    carton = "carton"
    chunk = "chunk"
    contents = "contents"
    cutlet = "cutlet"
    doughnut = "doughnut"
    egg = "egg"
    fish = "fish"
    foreshank = "foreshank"
    frankfurter = "frankfurter"
    fries = "fries"
    head = "head"
    jar = "jar"
    loin = "loin"
    pancake = "pancake"
    pizza = "pizza"
    rack = "rack"
    ribs = "ribs"
    roll = "roll"
    shank = "shank"
    shoulder = "shoulder"
    skin = "skin"
    wafers = "wafers"
    wrap = "wrap"
    bunch = "bunch"
    tablespoons_title = "Tablespoons"
    banana = "Banana"
    onion = "Onion"
    
    
#
# IMPORTANT:
# - Keep the UnitEnum class above stable (existing member names may be referenced in code).
# - To support a huge number of additional units, we extend UnitEnum at import-time by
#   loading values from `unit_enum_extra_units.json`.
#

_UnitEnumBase = UnitEnum_all_units  # preserve original curated members


def _load_extra_unit_values() -> list[str]:
    
    project_root = Path(os.getenv( "DATASET_ENUM_EXTRA_UNITS", "/dataset"))
    extra_path = project_root / "unit_enum_extra_units.json"
    # extra_path = Path(__file__).with_name("unit_enum_extra_units.json")
    if not extra_path.exists():
        return []
    try:
        data = json.loads(extra_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(data, list):
        return []
    return [x.strip() for x in data if isinstance(x, str) and x.strip()]


_NON_WORD = re.compile(r"[^0-9a-zA-Z_]+")

def _make_member_name(value: str, used_names: set[str]) -> str:
    """
    Deterministic enum member name generation for extra units.
    Base/curated member names remain unchanged.
    """
    s = value.strip().lower()
    s = s.replace("µ", "u").replace("μ", "u")
    s = s.replace("%", "pct")
    s = s.replace("&", "and")
    s = _NON_WORD.sub("_", s).strip("_")
    if not s:
        s = "unit"
        
    # if s[0].isdigit():
    #     s = f"u_{s}"
        
    # if s in {"class", "def", "return", "from", "import"}:
    #     s = f"unit_{s}"

    name = s
    i = 2
    while name in used_names:
        name = f"{s}_{i}"
        i += 1
    used_names.add(name)
    return name


def _extend_unit_enum(base_enum: type[Enum]) -> type[Enum]:
    members: dict[str, str] = {e.name: e.value for e in base_enum}  # type: ignore[attr-defined]
    used_names = set(members.keys())
    used_values = set(members.values())

    extras = sorted(set(_load_extra_unit_values()), key=lambda x: x.lower())
    for v in extras:
        if v in used_values:
            continue
        name = _make_member_name(v, used_names)
        members[name] = v
        used_values.add(v)

    # Create a str-backed Enum so pydantic treats values as strings
    return Enum("UnitEnum", members, type=str)


# Shadow UnitEnum with the extended version (everything below uses the extended enum)
UnitEnum_all_units = _extend_unit_enum(_UnitEnumBase)


class CookMethodEnum(str, Enum):
    raw = "raw"
    boiled = "boiled"          # (user wrote "boilered"; normalized to 'boiled')
    simmered = "simmered"
    steamed = "steamed"
    poached = "poached"
    blanched = "blanched"
    baked = "baked"
    roasted = "roasted"
    grilled = "grilled"
    broiled = "broiled"
    pan_fried = "pan_fried"
    deep_fried = "deep_fried"
    stir_fried = "stir_fried"
    pressure_cooked = "pressure_cooked"
    slow_cooked = "slow_cooked"
    sous_vide = "sous_vide"
    air_fried = "air_fried"
    smoked = "smoked"
    braised = "braised"



class DonenessEnum(str, Enum):
    blue_rare = "blue_rare"
    rare = "rare"
    medium_rare = "medium_rare"
    medium = "medium"
    medium_well = "medium_well"
    well_done = "well_done"    

class WeightField(BaseModel):
    value: float = Field(
        description=(
            "Numeric portion size value, e.g. 100, 300, 500. "
            "For 'per_serve', this is typically 1.0 (one serving)."
        )
    )
    unit: Literal["g", "ml", "per_serve", None] = Field(
        description=(
            "Portion unit, must be one of: 'g', 'ml', or 'per_serve'. "
            "For standardized foods, 'per_serve' means a typical serving "
            "size inferred from nutrition standards (e.g. 330 ml for a cola can)."
        )
    )


class WeightFieldLoose(BaseModel):
    """
    Decomposer-only WeightField where unit can be ANY string.
    Do NOT replace WeightField with this; other services depend on WeightField's strict units.
    """

    value: float = Field(
        description=(
            "Numeric portion size value, e.g. 100, 300, 500. "
            "If unit is not a standard unit, the value still represents a count/size."
        )
    )
    unit: Optional[str] = Field(
        default=None,
        description="Portion unit as free text (e.g., 'g', 'ml', 'per_serve', 'xlarge', 'pieces').",
    )


class IngredientExtractionInput(BaseModel):
    dish_name: str
    description: Optional[str] = None
    cuisine_type: Optional[str] = None
    serving_size: Optional[WeightField] = Field(
        default=WeightField(value=1, unit="per_serve"),
        description=(
            "Requested portion size for nutrient calculation. "
            "Examples: 100 g, 300 g, 500 ml, or 'per_serve'. "
            "If omitted, the system defaults to 100 g of the final dish."
        ),
    )

class SubIngredient(BaseModel):
    name: str = Field(description="Name of the sub-ingredient inside a composite ingredient")
    amount: float = Field(description="Estimated amount per serving")
    unit: UnitEnum  = Field(description="Unit of measurement, e.g., 'g', 'ml'")
    cook_method: Optional[CookMethodEnum] = Field(
        default=None,
        description="How this ingredient is cooked or prepared (e.g., 'grilled', 'boiled')."
    )


class SubIngredient_with_ID(BaseModel):
    id: int = Field(description="Stable sub-ingredient ID provided by the client")
    name: str = Field(description="Name of the sub-ingredient inside a composite ingredient")
    amount: float = Field(description="Estimated amount per serving")
    unit: UnitEnum_all_units = Field(description="Unit of measurement (supports extended units)")
    cook_method: Optional[CookMethodEnum] = Field(
        default=None,
        description="How this sub-ingredient is cooked or prepared (e.g., 'grilled', 'boiled')."
    )
    

class Ingredient_all_units(BaseModel):
    name: str = Field(description="Name of the ingredient (simple or composite)")
    amount: Optional[float] = Field(default=None, description="Estimated amount per serving")
    unit: Optional[UnitEnum_all_units] = Field(default=None, description="Unit of measurement")
    # NEW: cooking metadata at ingredient level
    cook_method: Optional[CookMethodEnum] = Field(
        default=None,
        description="How this ingredient is cooked or prepared (e.g., 'grilled', 'boiled')."
    )
    sub_ingredients: Optional[List[SubIngredient]] = Field(
        default=None,
        description="List of sub-ingredients if this is a composite ingredient"
    )


class Ingredient_all_units_with_id(BaseModel):
    id: int = Field(description="Stable ingredient ID provided by the client")
    name: str = Field(description="Name of the ingredient (simple or composite)")
    amount: Optional[float] = Field(default=None, description="Estimated amount per serving")
    unit: Optional[UnitEnum_all_units] = Field(default=None, description="Unit of measurement")
    cook_method: Optional[CookMethodEnum] = Field(
        default=None,
        description="How this ingredient is cooked or prepared (e.g., 'grilled', 'boiled')."
    )
    sub_ingredients: Optional[List[SubIngredient_with_ID]] = Field(
        default=None,
        description="List of sub-ingredients if this is a composite ingredient"
    )


class Ingredient(BaseModel):
    name: str = Field(description="Name of the ingredient (simple or composite)")
    amount: Optional[float] = Field(default=None, description="Estimated amount per serving")
    unit: Optional[UnitEnum ] = Field(default=None, description="Unit of measurement")
    # NEW: cooking metadata at ingredient level
    cook_method: Optional[CookMethodEnum] = Field(
        default=None,
        description="How this ingredient is cooked or prepared (e.g., 'grilled', 'boiled')."
    )
    sub_ingredients: Optional[List[SubIngredient]] = Field(
        default=None,
        description="List of sub-ingredients if this is a composite ingredient"
    )


class Ingredient_with_id(BaseModel):
    id: int = Field(description="Stable ingredient ID provided by the client")
    name: str = Field(description="Name of the ingredient (simple or composite)")
    amount: Optional[float] = Field(default=None, description="Estimated amount per serving")
    unit: Optional[UnitEnum] = Field(default=None, description="Unit of measurement, e.g., 'g', 'ml'")
    cook_method: Optional[CookMethodEnum] = Field(
        default=None,
        description="How this ingredient is cooked or prepared (e.g., 'grilled', 'boiled')."
    )
    sub_ingredients: Optional[List[SubIngredient_with_ID]] = Field(
        default=None,
        description="List of sub-ingredients if this is a composite ingredient"
    )



    


class output_serving_size(BaseModel):
    value: float = Field(description="Numeric portion size value, e.g. 100, 300, 500. For 'per_serve', this is typically 1.0 (one serving).")
    unit: Literal["g", "ml"]

class IngredientExtractionOutput(BaseModel):
    dish_name: str = Field(description="Name of the food dish")
    ingredients: List[Ingredient] = Field(description="List of ingredients with optional sub-ingredients")
    description: Optional[str] = None
    cuisine_type: Optional[str] = None


class BrandRoutingDetection(BaseModel):
    brand_hint: Optional[str] = Field(
        default=None,
        description="Detected packaged-beverage brand (e.g., 7up, sprite).",
    )
    route_usda_branded_first: List[str] = Field(
        default_factory=list,
        description="Ordered USDA routing priority (e.g., ['branded', 'sr']).",
    )
    item_type: Literal["beverage", "food", "ingredient"] = Field(
        default="food",
        description="Routing hint for item type: beverage, food, or ingredient.",
    )


class DemoIngredientNutrientRequest(BaseModel):
    dish_name: str
    description: Optional[str] = None
    serving_size: Optional["WeightFieldLoose"] = Field(
        default_factory=lambda: WeightFieldLoose(value=1, unit="per_serve"),
        description="Requested portion size for nutrient calculation in demo flow.",
    )
    cook_method: Optional[str] = None
    brand_hint: Optional[str] = None
    route_usda_branded_first: List[str] = Field(
        default_factory=list,
        description="Ordered USDA routing priority (e.g., ['branded', 'sr']).",
    )
    item_type: Optional[str] = None


class DemoIngredientNutrientRequestList(BaseModel):
    items: List[DemoIngredientNutrientRequest]
    is_combo: bool = False

class Ingredient_extractor_service_output(BaseModel):
    ingredients: IngredientExtractionOutput
    serving_size: output_serving_size


# ---------------- Recipe generation schemas ----------------

class RecipeGenerationInput(IngredientExtractionInput):
    """
    Accepts the same fields as IngredientExtractionInput, plus an optional model_name.
    This keeps the request compatible with the /extract-ingredients payload shape.
    """
    model_name: Optional[str] = Field(
        default="gpt5-low",
        description="LLM model alias/name used for recipe generation (e.g., gpt5-low, gpt-4o-mini, gpt-4.1).",
    )


class RecipeGenerationOutput(BaseModel):
    dish_name: str
    description: Optional[str] = None
    cuisine_type: Optional[str] = None
    # Echo back the ingredients used for recipe generation
    ingredients: List[Ingredient]
    # The generated recipe, formatted for human readability
    recipe: str


class RecipeGenerationServiceOutput(BaseModel):
    recipe_output: RecipeGenerationOutput
    # Total cost in USD for ingredient extraction + recipe generation.
    # total_cost_usd: float

 
class NutrientField(BaseModel):
    nutrientName: str = Field(description="Name of the nutrient")
    value: float = Field(description="Value of the nutrient")
    source: Literal[
        "CNF", "USDA", "AUSNUT", "McCance", "CIQUAL", "NUBEL",
        "FOODIE", "KORFCT", "JAPANFCT", "NUTTAB", "INFOODS", "ASIAFOODS"
    ]
    unit: str

    @field_validator('unit', mode='before')
    def normalize_unit(cls, v):
        v = v.strip().lower()
        UNIT_ALIASES = {
            "ug": "µg", "mcg": "µg", "μg": "µg",
            "mcg rae": "µg", "μg rae": "µg", "ug rae": "µg", "µg rae": "µg",
            "iu": "IU",
            "kcal": "kCal",
            "g": "g", "mg": "mg", "µg": "µg"
        }
        return UNIT_ALIASES.get(v, v)

    @model_validator(mode='after')
    def normalize_and_convert(self):
        CONVERSION_FACTORS = {
            ("IU", "µg", "Vitamin D"): 0.025,
            ("IU", "µg", "Vitamin A"): 0.3,
            ("mg", "g", None): 0.001,
            ("g", "mg", None): 1000,
            ("µg", "mg", None): 0.001,
            ("mg", "µg", None): 1000
        }

        expected_unit = EXPECTED_UNITS.get(self.nutrientName)
        unit = self.unit

        # Allow units that already match
        if expected_unit is None or unit == expected_unit:
            return self

        # Try to convert
        key = (unit, expected_unit, self.nutrientName)
        fallback_key = (unit, expected_unit, None)

        if key in CONVERSION_FACTORS:
            self.value *= CONVERSION_FACTORS[key]
            self.unit = expected_unit
        elif fallback_key in CONVERSION_FACTORS:
            self.value *= CONVERSION_FACTORS[fallback_key]
            self.unit = expected_unit
        else:
            # Instead of raising an error, accept unit if it's valid in context
            # You can also log or warn here instead
            pass

        return self
    

class NutrientOutput(BaseModel):
    dish_name: str
    nutrients: List[NutrientField]
    

# Full Input for when the nutrien agent run independently
class NutrientCalculationInput(BaseModel):
    dish_name: str
    source: Literal[
        "CNF", "USDA", "AUSNUT", "McCance", "CIQUAL", "NUBEL",
        "FOODIE", "KORFCT", "JAPANFCT", "NUTTAB", "INFOODS", "ASIAFOODS", None
    ]
    ingredients: List[Ingredient_all_units]


class IngredientsNutrientInput(BaseModel):
    source: Literal[
        "CNF", "USDA", "AUSNUT", "McCance", "CIQUAL", "NUBEL",
        "FOODIE", "KORFCT", "JAPANFCT", "NUTTAB", "INFOODS", "ASIAFOODS", None
    ] = Field(default="USDA", description="Source of the food data")
    cuisine_type: Optional[str] = None
    serving_size: Optional[WeightField] = Field(
        default=WeightField(value=100, unit="g"),
        description=(
            "Requested portion size for nutrient calculation. "
            "Examples: 100 g, 300 g, 500 ml, or 'per_serve'. "
            "If omitted, the system defaults to 100 g of the final dish."
        ),
    )
    ingredients: List[Ingredient_all_units_with_id]


class IngredientExtractionOutputWithId(BaseModel):
    ingredients: List[Ingredient_with_id] = Field(description="List of ingredients with ids")


class ExtractAndLabelAndCalculateNutrientWithId(BaseModel):
    ingredients: IngredientExtractionOutputWithId
    cuisine_type: Optional[str] = None
    allergen_labels: "AllergenLabelingOutput"
    diet_labels: "DietLabelingOutput"
    nutrients: NutrientOutput
    burning_rate: float
    serving_size: output_serving_size


class NutrientCalculationServiceOutput(BaseModel):
    nutrients: NutrientOutput
    burning_rate: float
    

class FoodLabelingInput(BaseModel):
    dish_name: str
    ingredients: List[Ingredient]

# class FoodLabelingOutput(BaseModel):
#     allergen_labels: List[str]
#     diet_labels: List[str]

class AllergenLabelingOutput(BaseModel):
    allergen_labels: List[str]


class DietLabelingOutput(BaseModel):
    diet_labels: List[str]


class ServeSize(BaseModel):
    value: Optional[float] = Field(default=1, description="Numeric portion size value, e.g. 100, 300, 500. For 'per_serve', this is typically 1.0 (one serving).")
    unit: Literal["g", "ml", "per_serve", None] = Field(
        default="per_serve",
        description=(
            "Portion unit, must be one of: 'g', 'ml', or 'per_serve'. "
            "For standardized foods, 'per_serve' means a typical serving "
            "size inferred from nutrition standards (e.g. 330 ml for a cola can)."
        )
    )
    
class IngredientNutrientRequest(BaseModel):
    dish_name: str
    description: Optional[str] = None
    cuisine_type: Optional[str] = None
    source: Literal[
        "CNF", "USDA", "AUSNUT", "McCance", "CIQUAL", "NUBEL",
        "FOODIE", "KORFCT", "JAPANFCT", "NUTTAB", "INFOODS", "ASIAFOODS"
    ] = Field(default="USDA", description="Source of the food")
    serving_size: Optional[WeightField] = Field(
        default=WeightField(value=1, unit="per_serve"),
        description=(
            "Requested portion size for nutrient calculation. "
            "Examples: 100 g, 300 g, 500 ml, or 'per_serve'. "
            "If omitted, the system defaults to 100 g of the final dish."
        ),
    )


class IngredientNutrientRequestLooseServingSize(BaseModel):
    """
    Decomposer-only output schema: same fields as IngredientNutrientRequest,
    but serving_size.unit is NOT restricted to a fixed Literal set.
    """

    dish_name: str
    description: Optional[str] = None
    cuisine_type: Optional[str] = None
    source: Literal[
        "CNF", "USDA", "AUSNUT", "McCance", "CIQUAL", "NUBEL",
        "FOODIE", "KORFCT", "JAPANFCT", "NUTTAB", "INFOODS", "ASIAFOODS"
    ] = Field(default="USDA", description="Source of the food")
    serving_size: Optional[WeightFieldLoose] = Field(
        default=None,
        description="Optional decomposed serving size (unit can be free text).",
    )


class FoodDecomposerRequest(BaseModel):
    """
    Minimal schema for the food decomposer call.
    Intentionally only includes dish_name and description.
    """

    dish_name: str
    description: Optional[str] = None


class FoodInput(BaseModel):
    dish_name: str
    description: Optional[str] = None
    serving_size: Optional[WeightField] = Field(
        default=WeightField(value=1, unit="per_serve"),
        description=(
            "Requested portion size for nutrient calculation. "
            "Examples: 100 g, 300 g, 500 ml, or 'per_serve'. "
            "If omitted, the system defaults to 100 g of the final dish."
        ),
    )
    

class FoodInputloss(BaseModel):
    dish_name: str
    description: Optional[str] = None
    serving_size: Optional[WeightFieldLoose] = Field(
        default=WeightFieldLoose(value=1, unit="per_serve"),
        description=(
            "Requested portion size for nutrient calculation. "
            "Examples: 100 g, 300 g, 500 ml, or 'per_serve'. "
            "If omitted, the system defaults to 100 g of the final dish."
        ),
    )    

    
class IngredientNutrientRequestList(BaseModel):
    items: List[IngredientNutrientRequest]


class IngredientNutrientRequestLooseServingSizeList(BaseModel):
    items: List[IngredientNutrientRequestLooseServingSize]


class ExtractAndCalculateNutrient(BaseModel):
    ingredients: IngredientExtractionOutput
    nutrients: NutrientOutput
    burning_rate: float
    serving_size: output_serving_size
    

class ExtractAndLabel(BaseModel):
    ingredients: IngredientExtractionOutput
    allergen_labels: Optional[AllergenLabelingOutput] = None
    diet_labels: Optional[DietLabelingOutput] = None

class ExtractAndLabelAndCalculateNutrient(BaseModel):
    ingredients: IngredientExtractionOutput
    allergen_labels: AllergenLabelingOutput
    diet_labels: DietLabelingOutput
    nutrients: NutrientOutput
    burning_rate: float
    serving_size: output_serving_size


# The folloing two classes has been added for flattening the generated ingredients from the first agent
class SimpleIngredient(BaseModel):
    name: str
    amount: float
    unit: UnitEnum
    cook_method: Optional[CookMethodEnum] = Field(
        default=None,
        description="How this ingredient is cooked or prepared (e.g., 'grilled', 'boiled')."
    )

class FlattenedIngredientList(BaseModel):
    dish_name: str
    ingredients: List[SimpleIngredient]

# This is the new schema that integrates database-ready descriptions:
class NutrientReadyIngredient(BaseModel):
    simple_ingredient: str = Field(description="Original simple ingredient name extracted by the first agent")
    nutrient_database_description: str = Field(description="Detailed ingredient description matching USDA or CNF database entries")

class NutrientReadyIngredientsOutput(BaseModel):
    dish_name: str = Field(description="Name of the food dish")
    nutrient_ready_ingredients: List[NutrientReadyIngredient] = Field(description="List of ingredients matched to nutrient database descriptions")

class IngredientDescriptionInput(BaseModel):
    dish_name: str
    description: Optional[str] = None
    cuisine_type: Optional[str] = None
    simple_ingredients: List[str]

# These two classes are used for calculating nutrients from standard tables like CNF, USDA, FDA,...
class NutrientMatchRequest(BaseModel):
    description: str
    source: str  # e.g., "USDA", "FDA", "CNF"
    top_k: int = 1

class NutrientMatchResponse(BaseModel):
    matched_food: str
    distance: float



# The folllowing two classes are used for returning the response of the api that is used for finding ingredient match from nutrient standard tables
class IngredientFoodMatch(BaseModel):
    ingredient: str
    description: str
    matched_food_id: int
    matched_description: str

class NutrientFoodIDResponse(BaseModel):
    dish_name: str
    matches: List[IngredientFoodMatch]


class SearchFoodRequest(BaseModel):
    query: str = Field(
        description="Free-text food name or description to search for in the USDA dataset."
    )
    page: int = Field(
        default=1,
        ge=1,
        description=(
            "1-based page index over the list of all matches for this query "
            "(page 1 = first page of matches)."
        ),
    )
    page_size: int = Field(
        default=20,
        ge=1,
        le=50,
        description=(
            "Number of matched foods to return per page (page size)."
        ),
    )


class FoodSearchResult(BaseModel):
    description: str = Field(description="Food description as stored in the USDA dataset.")
    data_type: str = Field(description="USDA data_type for the matched food.")
    fdc_id: str = Field(description="FDC ID of the matched food as a string.")
    score: float = Field(description="Similarity score between 0 and 1 (higher is more similar).")


class Pagable(BaseModel):
    page: int = Field(description="1-based page index used for this search.")
    page_size: int = Field(
        description="Number of matched foods returned (or attempted) per page."
    )
    found_elements: int = Field(
        description="Number of results actually returned in this page."
    )
    total_elements: int = Field(
        description=(
            "Total number of foods matching the query across the entire dataset "
            "(before paging)."
        )
    )
    total_pages: int = Field(
        description=(
            "Total number of pages over all matching foods for the given page_size."
        )
    )

class SearchFoodResponse(BaseModel):
    query: str = Field(description="Original search query.")
    results: List[FoodSearchResult] = Field(
        description="List of the closest matching foods to the query."
    )
    pagable: Pagable


class ConversionFactorsRequest(BaseModel):
    name: str = Field(
        description="Free-text ingredient/food name to retrieve permitted conversion units for."
    )


class ConversionFactorsResponse(BaseModel):
    name: str = Field(description="Echo of the requested ingredient/food name.")
    conversion_factors: List[str] = Field(
        default_factory=list,
        description="Permitted units (conversion factors are applied internally where needed).",
    )
