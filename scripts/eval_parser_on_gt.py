"""Run the parser on CORD's ground-truth words (perfect OCR) to isolate parser errors."""
import json

from datasets import load_dataset

import sys
from pathlib import Path

# Ajouter la racine du projet au chemin Python
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.item_alignment import align
from src.evaluation.json_metrics import micro_field_prf
from src.receipt_parser import group_rows, parse_lines


def gt_lines(valid_line: list) -> list[str]:
    words = []
    for line in valid_line:
        for w in line["words"]:
            q = w["quad"]
            ys = [q[f"y{i}"] for i in range(1, 5)]
            words.append(((min(ys) + max(ys)) / 2, max(ys) - min(ys), q["x1"], w["text"]))
    return group_rows(words)


def main() -> None:
    preds, refs = [], []
    for sample in load_dataset("naver-clova-ix/cord-v2", split="validation"):
        truth = json.loads(sample["ground_truth"])
        pred, ref = align(parse_lines(gt_lines(truth["valid_line"])), truth["gt_parse"])
        preds.append(pred)
        refs.append(ref)
    print(micro_field_prf(preds, refs))


if __name__ == "__main__":
    main()
