from pydantic import BaseModel, Field
from enum import Enum
from typing import List, Optional

class UnitEnum(str, Enum):
    gram = "g"
    milliliter = "ml"
    teaspoon = "teaspoon"
    count = "count"

class SubIngredient(BaseModel):
    name: str
    amount: float
    unit: UnitEnum

class Ingredient(BaseModel):
    name: str
    amount: Optional[float] = None
    unit: Optional[UnitEnum] = None
    sub_ingredients: Optional[List[SubIngredient]] = None

class IngredientExtractionOutput(BaseModel):
    dish_name: str
    ingredients: List[Ingredient]

class IngredientRequest(BaseModel):
    dish_name: str
    cuisine: Optional[str] = None
    description: Optional[str] = None

class Label(BaseModel):
    allergen_labels: List[str]
    diet_labels: List[str]

class LabelRequest(BaseModel):
    ingredients: List[str]
