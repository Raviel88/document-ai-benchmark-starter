"""Download/inspect CORD v2 without assuming a fixed column schema."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from datasets import load_dataset

DATASET_ID = "naver-clova-ix/cord-v2"
OUTPUT_DIR = Path("artifacts/cord_sample")


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading {DATASET_ID} ...")
    dataset = load_dataset(DATASET_ID)

    print("\nAvailable splits:")
    for split_name, split in dataset.items():
        print(f"- {split_name}: {len(split)} rows")
        print(f"  columns: {split.column_names}")
        print(f"  features: {split.features}")

    preferred_split = "train" if "train" in dataset else next(iter(dataset.keys()))
    sample = dataset[preferred_split][0]
    print(f"\nSample keys: {list(sample.keys())}")

    image_key = next(
        (key for key, value in sample.items() if hasattr(value, "save") and hasattr(value, "size")),
        None,
    )
    if image_key:
        image_path = OUTPUT_DIR / "sample_receipt.png"
        sample[image_key].convert("RGB").save(image_path)
        print(f"Saved sample image: {image_path}")
    else:
        print("No PIL-like image column found in the first sample.")

    label_keys = [key for key in sample.keys() if key != image_key]
    preview = {key: json_safe(sample[key]) for key in label_keys}
    annotation_path = OUTPUT_DIR / "sample_annotation.json"
    annotation_path.write_text(json.dumps(preview, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved annotation preview: {annotation_path}")
    print("\nAnnotation preview:")
    print(json.dumps(preview, indent=2, ensure_ascii=False)[:6000])

    print("\nNext: inspect the printed schema and confirm how ground-truth JSON is represented before writing the training Dataset class.")


if __name__ == "__main__":
    main()
