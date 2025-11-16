import argparse
import csv
import json
from pathlib import Path
from typing import Optional


def csv_to_jsonl(
    input_csv_path: str,
    output_jsonl_path: str,
    encoding: str = "utf-8",
    delimiter: Optional[str] = None,
) -> int:
    """
    Convert a CSV file to a JSONL file. Each CSV row becomes a single JSON object per line.

    Parameters:
      - input_csv_path: path to the source CSV file
      - output_jsonl_path: path where the JSONL file will be written
      - encoding: text encoding used to read the CSV (default: utf-8)
      - delimiter: CSV delimiter override (default: comma if not provided)

    Returns:
      - Number of rows written to the JSONL file
    """
    src = Path(input_csv_path)
    dst = Path(output_jsonl_path)

    if not src.exists() or not src.is_file():
        raise FileNotFoundError(f"CSV file not found: {src}")

    dst.parent.mkdir(parents=True, exist_ok=True)

    num_written = 0

    # Open CSV with universal newline handling for cross-platform compatibility
    with src.open("r", encoding=encoding, newline="") as f_in, dst.open(
        "w", encoding="utf-8", newline="\n"
    ) as f_out:
        reader_kwargs = {}
        if delimiter:
            reader_kwargs["delimiter"] = delimiter

        reader = csv.DictReader(f_in, **reader_kwargs)

        # Normalize potential BOM in first header cell
        if reader.fieldnames:
            reader.fieldnames = [
                (fn.lstrip("\ufeff") if isinstance(fn, str) else fn)
                for fn in reader.fieldnames
            ]

        for row in reader:
            # Ensure row is a plain dict with JSON-serializable values
            obj = {k: v for k, v in row.items()}
            f_out.write(json.dumps(obj, ensure_ascii=False))
            f_out.write("\n")
            num_written += 1

    return num_written


def main():
    ap = argparse.ArgumentParser(
        description="Convert a CSV file to JSONL (one JSON object per line)."
    )
    default_csv = "F:/my codes py/ai-services/data/yield.csv"
    default_jsonl = "F:/my codes py/ai-services/data/complete/yield.jsonl"
    ap.add_argument(
        "csv_path",
        nargs="?",
        default=default_csv,
        help=f"Path to the input CSV file. (default: {default_csv})",
    )
    ap.add_argument(
        "jsonl_path",
        nargs="?",
        default=default_jsonl,
        help=f"Path where the output JSONL file will be saved. (default: {default_jsonl})",
    )
    ap.add_argument(
        "--encoding",
        default="utf-8",
        help="Text encoding for reading the CSV (default: utf-8).",
    )
    ap.add_argument(
        "--delimiter",
        default=None,
        help="CSV delimiter override (default: comma).",
    )
    args = ap.parse_args()

    written = csv_to_jsonl(
        input_csv_path=args.csv_path,
        output_jsonl_path=args.jsonl_path,
        encoding=args.encoding,
        delimiter=args.delimiter,
    )
    print(f"✓ Wrote {written} rows to {args.jsonl_path}")


if __name__ == "__main__":
    main()


