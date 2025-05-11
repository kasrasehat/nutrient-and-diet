from pydantic import BaseModel, Field
from enum import Enum
from typing import List, Optional, Literal

class Label(BaseModel):
    # dish_name: str
    allergen_labels: List[str]
    diet_labels: List[str]


class UnitEnum(str, Enum):
    gram = "g"
    miligram = "mg"
    microgram = "µg"
    milliliter = "ml"
    teaspoon = "tsp"
    count = "count"
    tablespoon = "tbsp"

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

class NutrientField(BaseModel):
    value: float
    source: Literal[
        "CNF", "USDA", "AUSNUT", "McCance", "CIQUAL", "NUBEL",
        "FOODIE", "KORFCT", "JAPANFCT", "NUTTAB", "INFOODS", "ASIAFOODS"
    ]
    unit: str

    class Config:
        extra = "forbid"  # Prevent accidental fields


# Define subclasses that override the unit at runtime
class kCalField(NutrientField):
    def __init__(self, **data):
        data["unit"] = "kCal"
        super().__init__(**data)

class GramField(NutrientField):
    def __init__(self, **data):
        data["unit"] = "g"
        super().__init__(**data)

class MilligramField(NutrientField):
    def __init__(self, **data):
        data["unit"] = "mg"
        super().__init__(**data)

class MicrogramField(NutrientField):
    def __init__(self, **data):
        data["unit"] = "µg"
        super().__init__(**data)


# Macronutrients (always in grams)
class Macronutrients(BaseModel):
    protein: GramField
    carbohydrates: GramField
    fats: GramField


# Micronutrients (specific locked units)
class Micronutrients(BaseModel):
    vitamin_c: MilligramField
    vitamin_a: MicrogramField
    iron: MilligramField
    calcium: MilligramField
    sodium: MilligramField


# Full Output
class NutrientOutput(BaseModel):
    dish_name: str
    calories: kCalField
    macronutrients: Macronutrients
    micronutrients: Micronutrients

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


