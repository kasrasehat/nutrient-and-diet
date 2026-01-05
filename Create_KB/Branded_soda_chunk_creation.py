import argparse
import csv
import json
import time
import logging
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

from tqdm import tqdm  # type: ignore

CATEGORY_MAP_CACHE: Dict[Path, Dict[str, str]] = {}
BRANDED_SODA_CACHE: Dict[Path, Dict[str, Dict[str, object]]] = {}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

def get_project_root() -> Path:
    # Assuming this file lives in <project_root>/Create_KB/integrate_csv.py
    return Path(__file__).resolve().parent.parent


def get_data_directories(project_root: Path) -> List[Path]:
    data_root = project_root / "data"
    # Explicit folders as requested
    return [
        data_root / "FoodData_Central_branded_food_csv_2025-04-24",
    ]


def find_input_files(filename: str, directories: Iterable[Path]) -> List[Path]:
    input_files: List[Path] = []
    for directory in directories:
        candidate = directory / filename
        if candidate.exists() and candidate.is_file():
            input_files.append(candidate)
    return input_files


def iterate_rows_from_csv(file_path: Path) -> Iterable[Dict[str, str]]:
    with file_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            yield row


def count_csv_rows(file_path: Path) -> int:
    # Count total lines quickly in binary mode, then subtract header (1) to get data rows
    total_lines = 0
    with file_path.open("rb") as fb:
        # Read in chunks to avoid loading whole file into memory
        chunk = fb.read(1024 * 1024)
        while chunk:
            total_lines += chunk.count(b"\n")
            chunk = fb.read(1024 * 1024)
    # Guard against files without trailing newline; DictReader handles header automatically
    data_rows = max(total_lines - 1, 0)
    return data_rows


def extract_required_fields(row: Dict[str, str]) -> Tuple[str, str, str, str]:
    # Normalize keys to handle any accidental case differences
    normalized = {k.strip().lower(): v for k, v in row.items()}
    try:
        fdc_id = normalized["fdc_id"]
        data_type = normalized["data_type"]
        description = normalized["description"]
        category_id = normalized["food_category_id"]
    except KeyError as exc:
        missing_key = str(exc).strip("'")
        raise KeyError(
            f"Expected column '{missing_key}' not found in CSV row. "
            f"Available columns: {list(row.keys())}"
        )
    return fdc_id, data_type, description, category_id


def should_include_record(fdc_id: str, data_type: str, seen_ids: Set[str]) -> bool:
    if not fdc_id:
        return False
    if fdc_id in seen_ids:
        return False
    dt = (data_type or "").strip().lower()
    if dt in {"sample_food", "sub_sample_food"}:
        return False
    return True


def _load_branded_soda_index(branded_food_csv: Path) -> Dict[str, Dict[str, object]]:
    """
    Build an index of ONLY soda rows from branded_food.csv keyed by fdc_id.

    Stored fields:
      - branded_food_category
      - ingredients
      - serving_size
      - serving_size_unit
      - household_serving_fulltext
    """
    if branded_food_csv in BRANDED_SODA_CACHE:
        return BRANDED_SODA_CACHE[branded_food_csv]

    index: Dict[str, Dict[str, object]] = {}
    if not branded_food_csv.exists():
        BRANDED_SODA_CACHE[branded_food_csv] = index
        return index

    for row in iterate_rows_from_csv(branded_food_csv):
        lowered = {k.strip().lower(): v for k, v in row.items()}
        fdc_id = (lowered.get("fdc_id") or "").strip()
        if not fdc_id:
            continue

        branded_food_category = (lowered.get("branded_food_category") or "").strip()
        if branded_food_category.lower() != "soda":
            continue

        ingredients = (lowered.get("ingredients") or "").strip()
        serving_size_raw = (lowered.get("serving_size") or "").strip()
        serving_size_unit = (lowered.get("serving_size_unit") or "").strip()
        household_serving_fulltext = (lowered.get("household_serving_fulltext") or "").strip()

        serving_size: object = serving_size_raw
        if serving_size_raw != "":
            try:
                serving_size = float(serving_size_raw)
            except ValueError:
                serving_size = serving_size_raw

        index[fdc_id] = {
            "branded_food_category": branded_food_category,
            "ingredients": ingredients,
            "serving_size": serving_size,
            "serving_size_unit": serving_size_unit,
            "household_serving_fulltext": household_serving_fulltext,
        }

    BRANDED_SODA_CACHE[branded_food_csv] = index
    return index


def extract_soda_fields_from_auxiliary_data(
    fdc_id: str,
    auxiliary_data_files: List[Path],
) -> Tuple[bool, Optional[Dict[str, object]]]:
    """
    Extract soda-only branded fields from auxiliary_data_files (branded_food.csv).

    Returns:
      - (True, fields) if branded_food_category == 'soda'
      - (False, None) otherwise
    """
    if not fdc_id:
        return False, None

    for branded_food_csv in auxiliary_data_files:
        soda_index = _load_branded_soda_index(branded_food_csv)
        fields = soda_index.get(fdc_id)
        if fields:
            # Check again for safety
            category = str(fields.get("branded_food_category") or "").strip().lower()
            if category == "soda":
                return True, fields
            return False, None

    return False, None

def get_category_map_for_directory(directory: Path) -> Dict[str, str]:
    if directory in CATEGORY_MAP_CACHE:
        return CATEGORY_MAP_CACHE[directory]
    category_file = directory / "food_category.csv"
    mapping: Dict[str, str] = {}
    if category_file.exists():
        with category_file.open("r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                lowered = {k.strip().lower(): v for k, v in row.items()}
                cid = (lowered.get("id") or "").strip()
                desc = lowered.get("description") or ""
                if cid:
                    mapping[cid] = desc
    CATEGORY_MAP_CACHE[directory] = mapping
    return mapping


def build_base_records_for_food_csv(
    csv_path: Path,
    auxiliary_data_files: List[Path],
    category_map: Dict[str, str],
    seen_fdc_ids: Set[str],
) -> Dict[str, Dict[str, object]]:
    total_rows = count_csv_rows(csv_path)
    base_records: Dict[str, Dict[str, object]] = {}

    # We already have all soda rows in branded_food.csv; load once and do O(1) lookups per food.csv row.
    soda_fields_by_fdc: Dict[str, Dict[str, object]] = {}
    for branded_food_csv in auxiliary_data_files:
        soda_fields_by_fdc.update(_load_branded_soda_index(branded_food_csv))

    with tqdm(
        total=total_rows,
        desc=f"Scanning base rows {csv_path.name}",
        unit="rows",
        mininterval=0.5,
        smoothing=0.1,
        leave=False,
    ) as pbar:
        for row in iterate_rows_from_csv(csv_path):
            try:
                fdc_id, data_type, description, category_id = extract_required_fields(row)
            except KeyError:
                pbar.update(1)
                continue

            soda_fields = soda_fields_by_fdc.get(fdc_id)

            if should_include_record(fdc_id, data_type, seen_fdc_ids) and soda_fields:
                seen_fdc_ids.add(fdc_id)
                category_key = (category_id or "").strip()
                category_desc = category_map.get(category_key, "")
                base_records[fdc_id] = {
                    "fdc_id": fdc_id,
                    "data_type": data_type,
                    "description": description,
                    "category_desc": category_desc,
                    # Extra branded fields for soda
                    "branded_food_category": soda_fields.get("branded_food_category"),
                    "ingredients": soda_fields.get("ingredients"),
                    "serving_size": soda_fields.get("serving_size"),
                    "serving_size_unit": soda_fields.get("serving_size_unit"),
                    "household_serving_fulltext": soda_fields.get("household_serving_fulltext"),
                }
            pbar.update(1)
    return base_records


def collect_food_nutrients_for_fdc_ids(
    directory: Path,
    target_fdc_ids: Set[str],
) -> Tuple[Dict[str, List[Tuple[str, str]]], Set[str]]:
    fn_file = directory / "food_nutrient.csv"
    nutrients_by_fdc: Dict[str, List[Tuple[str, str]]] = {}
    needed_nutrient_ids: Set[str] = set()
    if not fn_file.exists() or not target_fdc_ids:
        return nutrients_by_fdc, needed_nutrient_ids

    total_rows = count_csv_rows(fn_file)
    with tqdm(
        total=total_rows,
        desc=f"Indexing nutrients {fn_file.name}",
        unit="rows",
        mininterval=0.5,
        smoothing=0.1,
        leave=False,
    ) as pbar:
        for row in iterate_rows_from_csv(fn_file):
            lowered = {k.strip().lower(): v for k, v in row.items()}
            fdc_id = (lowered.get("fdc_id") or "").strip()
            if fdc_id and fdc_id in target_fdc_ids:
                nutrient_id = (lowered.get("nutrient_id") or "").strip()
                amount = (lowered.get("amount") or "").strip()
                if nutrient_id:
                    nutrients_by_fdc.setdefault(fdc_id, []).append((nutrient_id, amount))
                    needed_nutrient_ids.add(nutrient_id)
            pbar.update(1)

    return nutrients_by_fdc, needed_nutrient_ids


def load_nutrient_info_for_ids(
    directory: Path,
    needed_nutrient_ids: Set[str],
) -> Dict[str, Tuple[str, str]]:
    nutrient_file = directory / "nutrient.csv"
    info_map: Dict[str, Tuple[str, str]] = {}
    if not nutrient_file.exists() or not needed_nutrient_ids:
        return info_map

    total_rows = count_csv_rows(nutrient_file)
    with tqdm(
        total=total_rows,
        desc=f"Loading nutrient info {nutrient_file.name}",
        unit="rows",
        mininterval=0.5,
        smoothing=0.1,
        leave=False,
    ) as pbar:
        for row in iterate_rows_from_csv(nutrient_file):
            lowered = {k.strip().lower(): v for k, v in row.items()}
            nid = (lowered.get("id") or "").strip()
            if nid and nid in needed_nutrient_ids:
                name = (lowered.get("name") or "").strip()
                unit_name = (lowered.get("unit_name") or "").strip().lower()
                info_map[nid] = (name, unit_name)
            pbar.update(1)

    return info_map


def write_jsonl(records: Iterable[Dict[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as out_f:
        for record in records:
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")


def integrate(filename: str) -> None:
    project_root = get_project_root()
    data_dirs = get_data_directories(project_root)
    inputs = find_input_files(filename, data_dirs)
    auxiliary_data_dirs = find_input_files("branded_food.csv", data_dirs)

    if not inputs:
        joined_dirs = "\n  - ".join(str(d) for d in data_dirs)
        logger.error("Input file '%s' not found in expected directories.", filename)
        raise FileNotFoundError(
            f"File '{filename}' was not found in any of the expected directories:\n  - {joined_dirs}"
        )

    seen_fdc_ids: Set[str] = set()
    output_records: List[Dict[str, str]] = []
    overall_start = time.perf_counter()

    logger.info("Starting integration for '%s' across %d dataset folder(s).", filename, len(inputs))

    for csv_path in inputs:
        directory = csv_path.parent
        logger.info("Dataset '%s' - processing file: %s", directory.name, csv_path.name)
        category_map = get_category_map_for_directory(directory)

        step_start = time.perf_counter()
        logger.info("Step 1/4 START: Scan base rows from %s", csv_path.name)
        base_records = build_base_records_for_food_csv(csv_path, auxiliary_data_dirs, category_map, seen_fdc_ids)
        logger.info(
            "Step 1/4 END: Scanned %s; %d base record(s) collected in %.2fs",
            csv_path.name,
            len(base_records),
            time.perf_counter() - step_start,
        )
        if not base_records:
            logger.warning("No base records collected for %s; skipping dataset.", csv_path.name)
            continue

        food_nutrient_path = directory / "food_nutrient.csv"
        if not food_nutrient_path.exists():
            logger.warning("Missing file: %s; nutrients will be empty for this dataset.", food_nutrient_path)
        step_start = time.perf_counter()
        logger.info(
            "Step 2/4 START: Index nutrients from %s for %d fdc_id(s)",
            food_nutrient_path.name,
            len(base_records),
        )
        nutrients_by_fdc, needed_nutrient_ids = collect_food_nutrients_for_fdc_ids(
            directory, set(base_records.keys())
        )
        matched_rows = sum(len(v) for v in nutrients_by_fdc.values())
        logger.info(
            "Step 2/4 END: Indexed %d nutrient row(s); %d unique nutrient_id(s) needed in %.2fs",
            matched_rows,
            len(needed_nutrient_ids),
            time.perf_counter() - step_start,
        )

        nutrient_csv_path = directory / "nutrient.csv"
        if not nutrient_csv_path.exists():
            logger.warning("Missing file: %s; nutrient names/units may be empty.", nutrient_csv_path)
        step_start = time.perf_counter()
        logger.info(
            "Step 3/4 START: Load nutrient info from %s for %d nutrient_id(s)",
            nutrient_csv_path.name,
            len(needed_nutrient_ids),
        )
        nutrient_info_map = load_nutrient_info_for_ids(directory, needed_nutrient_ids)
        unresolved = max(len(needed_nutrient_ids) - len(nutrient_info_map), 0)
        logger.info(
            "Step 3/4 END: Resolved %d nutrient_id(s); %d unresolved in %.2fs",
            len(nutrient_info_map),
            unresolved,
            time.perf_counter() - step_start,
        )

        step_start = time.perf_counter()
        logger.info(
            "Step 4/4 START: Attach nutrients to %d base record(s) for %s",
            len(base_records),
            csv_path.name,
        )
        with tqdm(
            total=len(base_records),
            desc=f"Attaching nutrients {csv_path.name}",
            unit="foods",
            mininterval=0.5,
            smoothing=0.1,
            leave=False,
        ) as pbar:
            for fdc_id, record in base_records.items():
                nutrients_raw = nutrients_by_fdc.get(fdc_id, [])
                nutrients_list: List[Dict[str, object]] = []
                for nid, amount_str in nutrients_raw:
                    name, unit = nutrient_info_map.get(nid, ("", ""))
                    if not name and not unit:
                        continue
                    try:
                        value: object = float(amount_str) if amount_str != "" else None
                    except ValueError:
                        value = None
                    nutrients_list.append(
                        {
                            "nutrient_name": name,
                            "unit": (unit or "").lower(),
                            "value": value,
                        }
                    )
                record["nutrients"] = nutrients_list
                pbar.update(1)

        output_records.extend(base_records.values())
        logger.info(
            "Step 4/4 END: Attached nutrients; dataset '%s' contributed %d record(s) in %.2fs",
            directory.name,
            len(base_records),
            time.perf_counter() - step_start,
        )

    output_path = project_root / "data" / "complete" / "branded_soda.json"
    write_jsonl(output_records, output_path)

    logger.info(
        "Completed integration. Wrote %d record(s) to '%s'. Processed %d dataset file(s) in %.2fs.",
        len(output_records),
        output_path,
        len(inputs),
        time.perf_counter() - overall_start,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Integrate USDA FoodData Central CSV rows across datasets into a JSONL file, "
            "deduplicated by fdc_id and excluding sample_food/sub_sample_food."
        )
    )
    parser.add_argument(
        "--file",
        "-f",
        default="food.csv",
        help="CSV filename to read within each dataset directory (default: food.csv)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    integrate(args.file)


if __name__ == "__main__":
    main()


