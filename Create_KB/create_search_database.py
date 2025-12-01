import csv
import json
import logging
from pathlib import Path
from typing import Dict


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)


def get_project_root() -> Path:
    """
    Return the project root directory.

    This file lives in <project_root>/Create_KB/create_search_database.py
    so we go two levels up from here.
    """
    return Path(__file__).resolve().parent.parent


def build_search_dataset(csv_path: Path) -> Dict[str, Dict[str, str]]:
    """
    Read a FoodData Central-style food.csv file and build a dictionary
    mapping each food description to its data_type and fdc_id.

    Only rows whose data_type is NOT in
    {"sample_food", "sub_sample_food", "branded_food"} are included.
    """
    excluded_types = {"sample_food", "sub_sample_food", "branded_food"}
    search_index: Dict[str, Dict[str, str]] = {}

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    logger.info("Building search dataset from '%s'", csv_path)

    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Normalize keys for robustness
            normalized = {k.strip().lower(): (v or "").strip() for k, v in row.items()}

            description = normalized.get("description", "")
            data_type = normalized.get("data_type", "")
            fdc_id = normalized.get("fdc_id", "")

            if not description or not data_type or not fdc_id:
                # Skip incomplete rows
                continue

            if data_type.lower() in excluded_types:
                # Skip unwanted data types
                continue

            if description in search_index:
                # Keep the first occurrence for a given description and ignore duplicates
                continue

            search_index[description] = {
                "data_type": data_type,
                "fdc_id": fdc_id,
            }

    logger.info("Built search dataset with %d unique descriptions", len(search_index))
    return search_index


def write_search_dataset(dataset: Dict[str, Dict[str, str]], output_path: Path) -> None:
    """
    Write the search dataset dictionary to a JSON file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
    logger.info("Wrote search dataset JSON to '%s'", output_path)


def main() -> None:
    project_root = get_project_root()
    input_csv = project_root / "data" / "food.csv"
    output_json = project_root / "data" / "search_dataset.json"

    dataset = build_search_dataset(input_csv)
    write_search_dataset(dataset, output_json)


if __name__ == "__main__":
    main()


