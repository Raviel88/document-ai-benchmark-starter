"""Tesseract + rule parser on CORD validation (keep the test split for the final run)."""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from datasets import load_dataset

from src.evaluation.item_alignment import align
from src.evaluation.json_metrics import micro_field_prf
from src.receipt_parser import group_rows, parse_lines

WINDOWS_EXE = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if Path(WINDOWS_EXE).exists():
    pytesseract.pytesseract.tesseract_cmd = WINDOWS_EXE


# Usage: python -m scripts.evaluate_tesseract_parser [psm] [echelle] [ombre]
PSM = sys.argv[1] if len(sys.argv) > 1 else "4"
SCALE = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
SHADOW = "ombre" in sys.argv[3:]
RUN = f"psm{PSM}_x{SCALE:g}" + ("_ombre" if SHADOW else "")


def remove_shadow(gray):
    """Divide by the estimated paper brightness to even out the lighting."""
    closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
    return cv2.divide(gray, cv2.GaussianBlur(closed, (0, 0), 15), scale=255)


def ocr_lines(image) -> list[str]:
    gray = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    if SHADOW:
        gray = remove_shadow(gray)
    gray = cv2.resize(gray, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    data = pytesseract.image_to_data(
        gray, lang="eng", config=f"--psm {PSM}", output_type=pytesseract.Output.DICT
    )
    return group_rows([
        (data["top"][i] + data["height"][i] / 2, data["height"][i], data["left"][i], text.strip())
        for i, text in enumerate(data["text"]) if text.strip()
    ])


def main() -> None:
    preds, refs, details = [], [], []
    start = time.perf_counter()
    for sample in load_dataset("naver-clova-ix/cord-v2", split="validation"):
        lines = ocr_lines(sample["image"])
        parsed = parse_lines(lines)
        truth = json.loads(sample["ground_truth"])["gt_parse"]
        pred, ref = align(parsed, truth)
        preds.append(pred)
        refs.append(ref)
        details.append({"lines": lines, "prediction": parsed, "reference": truth})
    seconds = (time.perf_counter() - start) / len(preds)
    print(f"Réglage : {RUN}")
    print(micro_field_prf(preds, refs))
    print(f"Temps moyen par ticket : {seconds:.2f} s")
    out = Path(f"reports/results/tesseract_parser_validation_{RUN}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
