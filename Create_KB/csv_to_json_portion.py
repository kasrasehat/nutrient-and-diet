
import csv
import json
from pathlib import Path
from typing import Dict, Any


def build_portion_json() -> None:
    """
    Read USDA CSVs line by line (both SR Legacy and Foundation) and build
    a unified portion.json.

    Uses:
      - data/FoodData_Central_foundation_food_csv_2025-04-24/food.csv
      - data/FoodData_Central_foundation_food_csv_2025-04-24/food_portion.csv
      - data/FoodData_Central_foundation_food_csv_2025-04-24/measure_unit.csv
      - data/FoodData_Central_sr_legacy_food_csv_2018-04/food.csv
      - data/FoodData_Central_sr_legacy_food_csv_2018-04/food_portion.csv
      - data/FoodData_Central_sr_legacy_food_csv_2018-04/measure_unit.csv

    Output:
      - data/portion.json
    """
    # Project root: .../ai-services
    base_dir = Path(__file__).resolve().parents[1]
    data_root = base_dir / "data"

    # Main dict across *both* datasets: {food_desc: {...}}
    portions: Dict[str, Dict[str, Any]] = {}

    # Process both Foundation and SR Legacy folders
    dataset_dirs = [
        "FoodData_Central_foundation_food_csv_2025-04-24",
        "FoodData_Central_sr_legacy_food_csv_2018-04",
    ]

    for dataset_name in dataset_dirs:
        data_dir = data_root / dataset_name

        food_csv = data_dir / "food.csv"
        portion_csv = data_dir / "food_portion.csv"

        # Foundation has measure_unit_id + measure_unit.csv,
        # SR Legacy will be treated differently.
        measure_unit_csv = data_dir / "measure_unit.csv"

        if not (food_csv.exists() and portion_csv.exists()):
            # Skip silently if this dataset is not present
            continue

        # 1) fdc_id -> food_name (description) from food.csv
        fdc_to_name: Dict[int, str] = {}
        with food_csv.open("r", encoding="utf-8-sig", newline="") as f_food:
            reader = csv.DictReader(f_food)
            for row in reader:
                try:
                    fdc_id = int(row["fdc_id"])
                except (KeyError, ValueError, TypeError):
                    continue
                desc = (row.get("description") or "").strip()
                if not desc:
                    continue
                fdc_to_name[fdc_id] = desc

        is_foundation = dataset_name == "FoodData_Central_foundation_food_csv_2025-04-24"

        # 2) Foundation: measure_unit_id -> conversion_name from measure_unit.csv
        unit_id_to_name: Dict[int, str] = {}
        if is_foundation and measure_unit_csv.exists():
            with measure_unit_csv.open("r", encoding="utf-8-sig", newline="") as f_mu:
                reader = csv.DictReader(f_mu)
                for row in reader:
                    try:
                        unit_id = int(row["id"])
                    except (KeyError, ValueError, TypeError):
                        continue
                    name = (row.get("name") or "").strip()
                    if not name:
                        continue
                    unit_id_to_name[unit_id] = name

        # 3) Read food_portion.csv line by line for this dataset
        with portion_csv.open("r", encoding="utf-8-sig", newline="") as f_portion:
            reader = csv.DictReader(f_portion)
            for row in reader:
                # fdc_id and food name
                try:
                    fdc_id = int(row["fdc_id"])
                except (KeyError, ValueError, TypeError):
                    continue

                food_name = fdc_to_name.get(fdc_id)
                if not food_name:
                    continue

                # ---------- Dataset-specific handling ----------
                if is_foundation:
                    # Foundation: food_desc = food_name + optional modifier
                    modifier = (row.get("modifier") or "").strip()
                    if modifier:
                        food_desc = f"{food_name}, {modifier}"
                    else:
                        food_desc = food_name

                    # use measure_unit_id + measure_unit.csv for conversion name
                    try:
                        measure_unit_id = int(row.get("measure_unit_id") or 0)
                    except (ValueError, TypeError):
                        measure_unit_id = 0

                    conversion_name = unit_id_to_name.get(measure_unit_id)
                else:
                    # SR Legacy: only use food_name for food_desc
                    # and treat the modifier text as the "unit" name.
                    measure_unit_id = (row.get("measure_unit_id") or "").strip()
                    if measure_unit_id=="9999":
                        food_desc = food_name
                        modifier = (row.get("modifier") or "").strip()
                        amount = (row.get("amount") or "").strip()
                        # use modifier and amount as conversion name (e.g. "serving", "serving 1 roll with icing")
                        conversion_name = str(amount) + " " + modifier if modifier else None
                    else:
                        food_desc = food_name
                        modifier = (row.get("modifier") or "").strip()
                        # use modifier as conversion name (e.g. "serving", "serving 1 roll with icing")
                        conversion_name = unit_id_to_name.get(measure_unit_id)

                gram_weight_raw = (row.get("gram_weight") or "").strip()
                if not conversion_name or not gram_weight_raw:
                    continue

                try:
                    gram_weight = float(gram_weight_raw)
                except ValueError:
                    continue

                if food_desc not in portions:
                    portions[food_desc] = {
                        "food_desc": food_desc,
                        "fdc_id": fdc_id,
                        "food_name": food_name,
                        "modifier": modifier,
                        "conversion_factors": {},
                    }

                # If same food_desc appears again (either same or other dataset)
                # with another unit, just add/update factor
                portions[food_desc]["conversion_factors"][conversion_name] = gram_weight

    # 4) Save values to E:\codes_py\ai-services\data/portion.json
    output_path = base_dir / "data" / "portion.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f_out:
        json.dump(list(portions.values()), f_out, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    build_portion_json()


