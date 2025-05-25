from pydantic import BaseModel, Field, field_validator
from enum import Enum
from typing import List, Optional, Literal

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
    # miligram = "mg"
    # microgram = "µg"
    milliliter = "ml"
    # liter = "l"
    # teaspoon = "tsp"
    # tablespoon = "tbsp"
    # cup = "cup"
    # ounce = "oz"
    # kilogram = "kg"
    # count = "count"
    

class IngredientExtractionInput(BaseModel):
    dish_name: str
    description: Optional[str] = None
    cuisine_type: Optional[str] = None

class SubIngredient(BaseModel):
    name: str = Field(description="Name of the sub-ingredient inside a composite ingredient")
    amount: float = Field(description="Estimated amount per serving")
    unit: UnitEnum  = Field(description="Unit of measurement, e.g., 'g', 'ml'")


class Ingredient(BaseModel):
    name: str = Field(description="Name of the ingredient (simple or composite)")
    amount: Optional[float] = Field(default=None, description="Estimated amount per serving")
    unit: Optional[UnitEnum ] = Field(default=None, description="Unit of measurement")
    sub_ingredients: Optional[List[SubIngredient]] = Field(
        default=None,
        description="List of sub-ingredients if this is a composite ingredient"
    )


class IngredientExtractionOutput(BaseModel):
    dish_name: str = Field(description="Name of the food dish")
    ingredients: List[Ingredient] = Field(description="List of ingredients with optional sub-ingredients")
    description: Optional[str] = None
    cuisine_type: Optional[str] = None


 
class NutrientField(BaseModel):
    nutrientName: NutrientNames
    value: float
    source: Literal[
        "CNF", "USDA", "AUSNUT", "McCance", "CIQUAL", "NUBEL",
        "FOODIE", "KORFCT", "JAPANFCT", "NUTTAB", "INFOODS", "ASIAFOODS"
    ]
    unit: str

    @field_validator('unit', mode='before')
    def normalize_unit(cls, v):
        UNIT_ALIASES = {
            "ug": "µg", "mcg": "µg", "μg": "µg",
            "iu": "IU"  
        }
        return UNIT_ALIASES.get(v.lower(), v)

    @field_validator('value', mode='after')
    def convert_units(cls, v, info):
        unit = info.data.get('unit')
        nutrient_name = info.data.get('nutrientName')
        expected_unit = EXPECTED_UNITS.get(nutrient_name)

        CONVERSION_FACTORS = {
            ("mg", "g"): 0.001,
            ("g", "mg"): 1000,
            ("µg", "mg"): 0.001,
            ("mg", "µg"): 1000,
        }

        # Special handling for IU to µg
        if unit == "IU" and expected_unit == "µg":
            if nutrient_name == "Vitamin D":
                # 1 IU Vitamin D = 0.025 µg
                info.data['unit'] = "µg"
                return v * 0.025
            elif nutrient_name == "Vitamin A":
                # 1 IU Vitamin A = 0.3 µg
                info.data['unit'] = "µg"
                return v * 0.3

        # General conversion
        if unit != expected_unit:
            conversion_key = (unit, expected_unit)
            if conversion_key in CONVERSION_FACTORS:
                factor = CONVERSION_FACTORS[conversion_key]
                info.data['unit'] = expected_unit
                return v * factor

        return v



class NutrientOutput(BaseModel):
    dish_name: str
    nutrients: List[NutrientField]

# Full Input for when the nutrien agent run independently
class NutrientCalculationInput(BaseModel):
    dish_name: str
    source: Literal[
        "CNF", "USDA", "AUSNUT", "McCance", "CIQUAL", "NUBEL",
        "FOODIE", "KORFCT", "JAPANFCT", "NUTTAB", "INFOODS", "ASIAFOODS"
    ]
    ingredients: List[Ingredient]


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

class IngredientNutrientRequest(BaseModel):
    dish_name: str
    description: Optional[str] = None
    cuisine_type: Optional[str] = None
    source: Literal[
        "CNF", "USDA", "AUSNUT", "McCance", "CIQUAL", "NUBEL",
        "FOODIE", "KORFCT", "JAPANFCT", "NUTTAB", "INFOODS", "ASIAFOODS"
    ]

class ExtractAndCalculateNutrient(BaseModel):
    ingredients: IngredientExtractionOutput
    nutrients: NutrientOutput

class ExtractAndLabel(BaseModel):
    ingredients: IngredientExtractionOutput
    allergen_labels: Optional[AllergenLabelingOutput] = None
    diet_labels: Optional[DietLabelingOutput] = None

class ExtractAndLabelAndCalculateNutrient(BaseModel):
    ingredients: IngredientExtractionOutput
    allergen_labels: AllergenLabelingOutput
    diet_labels: DietLabelingOutput
    nutrients: NutrientOutput


# The folloing two classes has been added for flattening the generated ingredients from the first agent
class SimpleIngredient(BaseModel):
    name: str
    amount: float
    unit: UnitEnum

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

