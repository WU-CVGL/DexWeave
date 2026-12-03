"""Repository-local dataset inputs and optimization outputs."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data"
DATASET_ROOTS = {name: DATA_ROOT / name.upper() for name in ("humoto", "grab", "omomo", "lafan1")}
SOURCE_ROOTS = {**DATASET_ROOTS, "lafan1": DATASET_ROOTS["lafan1"] / "lafan1"}
OUTPUT_ROOTS = {name: root / "optimized_result" for name, root in DATASET_ROOTS.items()}
