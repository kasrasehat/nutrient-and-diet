import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from utils import CostAccumulator, StepTimer


LOG_DIR = Path(__file__).resolve().parent / "data"
LOG_FILE = LOG_DIR / "log.txt"


def get_logger(name: str = "ai_services") -> logging.Logger:
    """
    Return a configured logger that writes to data/log.txt.

    Configuration is applied only once per process; subsequent calls
    with any name will reuse the same handlers.
    """
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(name)s - %(message)s"
    )

    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger.propagate = False

    return logger


def _write_run_log(
    timer: StepTimer,
    cost_acc: CostAccumulator,
    output_dir: Optional[Path] = None,
) -> None:
    """
    Append per-run timing + cost summary to:
    - the structured record file (data/record.txt by default)
    - the standard app logger (writes to data/log.txt via this module)
    """
    try:
        out_dir = output_dir or LOG_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        run_id = timer.request_id
        file_path = out_dir / "record.txt"

        # Use the canonical app logger to avoid creating new per-module handlers
        logger = get_logger()

        # Also log to standard logger (goes to data/log.txt)
        logger.info("[RUN] %s at %s", run_id, datetime.now().isoformat())
        logger.info("[RUN] ==== TIMES ====")
        for line in timer.get_summary_lines():
            logger.info("[RUN] %s", line)
        logger.info("[RUN] ==== COSTS ====")
        for rec in cost_acc.history():
            logger.info("[RUN] %s", str(rec))
        logger.info("[RUN] Grand Total (USD): %.6f", cost_acc.total_cost())

        # Append to a structured record file
        with file_path.open("a", encoding="utf-8") as f:
            f.write(f"RUN {run_id}  at {datetime.now().isoformat()}\n")
            f.write("==== TIMES ====\n")
            for line in timer.get_summary_lines():
                f.write(line + "\n")
            f.write("\n==== COSTS ====\n")
            # Per-call history
            history = cost_acc.history()
            for rec in history:
                f.write(str(rec) + "\n")
            # Totals by model
            totals = cost_acc.totals_by_model()
            if totals:
                f.write("\n-- Totals by model --\n")
                for model, breakdown in totals.items():
                    f.write(f"{model}: {breakdown}\n")
            f.write(f"\nGrand Total (USD): {cost_acc.total_cost():.6f}\n")
            f.write("\n----------------------------------------\n\n")
        logger.info("🧾 Appended run log: %s", str(file_path))
    except Exception as e:
        try:
            get_logger().warning("⚠️ Failed to write run log: %s", e)
        except Exception:
            # If logger configuration itself is broken, don't crash the request.
            pass

