"""
Build a unified list of "existing units" used by the portion conversion dataset.

Source of units:
- `Create_KB/csv_to_json_portion.py`: the `conversion_name` field (measure unit name) is treated as the unit.
- `app/models/schemas.py:UnitEnum`: if a UnitEnum value does not exist in the portion-derived units,
  it will be added (union).

Note: This file name contains dashes, so it is intended to be run as a script, not imported.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Optional, Set, List


def _read_unit_id_map(measure_unit_csv: Path) -> dict[int, str]:
    unit_id_to_name: dict[int, str] = {}
    if not measure_unit_csv.exists():
        return unit_id_to_name
    with measure_unit_csv.open("r", encoding="utf-8-sig", newline="") as f_mu:
        reader = csv.DictReader(f_mu)
        for row in reader:
            try:
                unit_id = int(row["id"])
            except (KeyError, ValueError, TypeError):
                continue
            name = (row.get("name") or "").strip()
            if name:
                unit_id_to_name[unit_id] = name
    return unit_id_to_name


def _units_from_usda_csvs(base_dir: Path) -> Set[str]:
    """
    Mimics the unit extraction logic from `Create_KB/csv_to_json_portion.py`,
    but only collects the `conversion_name` values.
    """
    data_root = base_dir / "data"
    dataset_dirs = [
        "FoodData_Central_foundation_food_csv_2025-04-24",
        "FoodData_Central_sr_legacy_food_csv_2018-04",
    ]

    units: Set[str] = set()
    for dataset_name in dataset_dirs:
        data_dir = data_root / dataset_name
        portion_csv = data_dir / "food_portion.csv"
        measure_unit_csv = data_dir / "measure_unit.csv"

        if not portion_csv.exists():
            continue

        unit_id_to_name = _read_unit_id_map(measure_unit_csv)
        is_foundation = dataset_name == "FoodData_Central_foundation_food_csv_2025-04-24"

        with portion_csv.open("r", encoding="utf-8-sig", newline="") as f_portion:
            reader = csv.DictReader(f_portion)
            for row in reader:
                conversion_name: Optional[str] = None

                if is_foundation:
                    try:
                        measure_unit_id = int(row.get("measure_unit_id") or 0)
                    except (ValueError, TypeError):
                        measure_unit_id = 0
                    conversion_name = unit_id_to_name.get(measure_unit_id)
                else:
                    measure_unit_id_raw = (row.get("measure_unit_id") or "").strip()
                    if measure_unit_id_raw == "9999":
                        modifier = (row.get("modifier") or "").strip()
                        amount = (row.get("amount") or "").strip()
                        conversion_name = f"{amount} {modifier}".strip() if modifier else None
                    else:
                        try:
                            measure_unit_id = int(measure_unit_id_raw or 0)
                        except (ValueError, TypeError):
                            measure_unit_id = 0
                        conversion_name = unit_id_to_name.get(measure_unit_id)

                if conversion_name and conversion_name.strip():
                    units.add(conversion_name.strip())

    return units


def _units_from_portion_json(base_dir: Path) -> Set[str]:
    """
    Fallback: read `data/portion.json` (output of csv_to_json_portion.py) and
    collect keys of `conversion_factors`.
    """
    portion_json = base_dir / "data" / "portion.json"
    if not portion_json.exists():
        return set()

    try:
        data = json.loads(portion_json.read_text(encoding="utf-8"))
    except Exception:
        return set()

    units: Set[str] = set()
    if isinstance(data, list):
        for item in data:
            if not isinstance(item, dict):
                continue
            conv = item.get("conversion_factors")
            if isinstance(conv, dict):
                for k in conv.keys():
                    if isinstance(k, str) and k.strip():
                        units.add(k.strip())
    return units


def get_existed_units() -> List[str]:
    """
    Return a sorted list of existed units.

    - Primary source: USDA CSVs as parsed by `Create_KB/csv_to_json_portion.py` logic.
    - Fallback: `data/portion.json` if CSVs are unavailable.
    - Union: ensures every `UnitEnum` value in `app/models/schemas.py` is included.
    """
    base_dir = Path(__file__).resolve().parents[1]

    units = _units_from_usda_csvs(base_dir)
    if not units:
        units = _units_from_portion_json(base_dir)

    # Ensure project root is on sys.path so `import app...` works in Debug Console too
    project_root = str(base_dir)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    # Then check UnitEnum; if not present, add to existed units
    try:
        from app.models.schemas import UnitEnum

        units |= {u.value for u in UnitEnum}
    except Exception as e:
        print(f"Error loading UnitEnum: {e}")
        pass

    return sorted(units, key=lambda s: s.lower())


def _read_extra_units(extra_json_path: Path) -> Set[str]:
    if not extra_json_path.exists():
        return set()
    try:
        data = json.loads(extra_json_path.read_text(encoding="utf-8"))
    except Exception:
        return set()
    if not isinstance(data, list):
        return set()
    return {x.strip() for x in data if isinstance(x, str) and x.strip()}


def _write_extra_units(extra_json_path: Path, units: Set[str]) -> None:
    extra_json_path.write_text(
        json.dumps(sorted(units, key=lambda s: s.lower()), ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )


def sync_unit_enum_extras(dry_run: bool = False) -> dict[str, object]:
    """
    Discover portion units and append missing ones into `app/models/unit_enum_extra_units.json`.
    After syncing, importing `UnitEnum` will include all values (base + extras).
    """
    base_dir = Path(__file__).resolve().parents[1]

    portion_units = _units_from_usda_csvs(base_dir) or _units_from_portion_json(base_dir)

    # Ensure project root is on sys.path so `import app...` works
    project_root = str(base_dir)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    # Base enum = the curated members in schemas.py (lines 46-170)
    from app.models.schemas import _UnitEnumBase

    base_values = {u.value for u in _UnitEnumBase}  # type: ignore[attr-defined]
    extra_path = base_dir / "app" / "models" / "unit_enum_extra_units.json"
    existing_extras = _read_extra_units(extra_path)

    missing = {u for u in portion_units if u not in base_values and u not in existing_extras}
    new_extras = set(existing_extras) | set(missing)

    if missing and not dry_run:
        extra_path.parent.mkdir(parents=True, exist_ok=True)
        _write_extra_units(extra_path, new_extras)

    return {
        "portion_units": len(portion_units),
        "base_values": len(base_values),
        "existing_extras": len(existing_extras),
        "missing_added": len(missing),
        "final_extras": len(new_extras),
        "extra_json_path": str(extra_path),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Sync missing portion units into app/models/unit_enum_extra_units.json "
            "and/or print the full unit list."
        )
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not write to unit_enum_extra_units.json; only show summary.",
    )
    parser.add_argument(
        "--print",
        dest="do_print",
        action="store_true",
        help="Print the full list of existed units to stdout.",
    )
    args = parser.parse_args()

    summary = sync_unit_enum_extras(dry_run=args.dry_run)
    print("Sync summary: " + ", ".join(f"{k}={v}" for k, v in summary.items()))

    if args.do_print:
        units = get_existed_units()
        print(f"Total existed units: {len(units)}")
        for u in units:
            print(u)