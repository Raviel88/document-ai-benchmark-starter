"""Tesseract vs Donut: same tickets, same metric, same timing.

python -m scripts.compare_models                  # validation, FP32
python -m scripts.compare_models --fp16
python -m scripts.compare_models --split test     # final run only
"""
import argparse
import json
import statistics
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--split", default="validation", choices=["validation", "test"])
parser.add_argument("--fp16", action="store_true", help="Donut en demi-précision (GPU)")
parser.add_argument("--limit", type=int, help="essai rapide sur N tickets")
args = parser.parse_args()

# The Tesseract script reads its settings from sys.argv when imported.
sys.argv = [sys.argv[0], "4", "1.5", "ombre"]

import torch
from datasets import load_dataset
from transformers import DonutProcessor, VisionEncoderDecoderModel

from scripts.evaluate_tesseract_parser import ocr_lines
from src.evaluation.evaluate import (
    MODEL_NAME, OUTPUT_DIR, calculate_scores, compare_documents, predict,
)
from src.receipt_parser import parse_lines

WARMUP = 5


def as_lists(node):
    """Give menu and sub the same list shape in predictions and references."""
    if isinstance(node, list):
        return [as_lists(v) for v in node]
    if not isinstance(node, dict):
        return node
    return {
        k: as_lists(v if isinstance(v, list) else [v]) if k in ("menu", "sub") else as_lists(v)
        for k, v in node.items()
    }


def run(name, extract, samples):
    for image, _ in samples[:WARMUP]:
        extract(image)
    counts, times, details, exact = [0, 0, 0], [], [], 0
    for index, (image, truth) in enumerate(samples):
        start = time.perf_counter()
        prediction = extract(image)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
        score = compare_documents(as_lists(truth), as_lists(prediction), normalize=True)
        for i, key in enumerate(("true_positive", "false_positive", "false_negative")):
            counts[i] += score[key]
        exact += score["exact_match"]
        details.append({"document": index, "prediction": prediction, "reference": truth})
    scores = calculate_scores(*counts)
    ranked = sorted(times)
    summary = {
        "precision": scores["precision"],
        "recall": scores["recall"],
        "f1": scores["f1"],
        "exact_match": exact / len(samples),
        "latence_mediane_ms": statistics.median(times),
        "latence_p95_ms": ranked[max(0, -(-95 * len(ranked) // 100) - 1)],
    }
    path = OUTPUT_DIR / f"comparaison_{name}_{args.split}.json"
    path.write_text(json.dumps({"resume": summary, "documents": details}, indent=2,
                               ensure_ascii=False), encoding="utf-8")
    return summary


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset("naver-clova-ix/cord-v2", split=args.split)
    if args.limit:
        dataset = dataset.select(range(args.limit))
    samples = [(s["image"].convert("RGB"), json.loads(s["ground_truth"])["gt_parse"])
               for s in dataset]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    fp16 = args.fp16 and device == "cuda"
    processor = DonutProcessor.from_pretrained(MODEL_NAME)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME).to(device).eval()
    if fp16:
        model.half()

    def donut(image):
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
            return predict(image, processor, model, device)

    results = {"tesseract": run("tesseract", lambda im: parse_lines(ocr_lines(im)), samples)}
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    name = "donut_fp16" if fp16 else "donut_fp32"
    results[name] = run(name, donut, samples)
    if device == "cuda":
        results[name]["vram_pic_gib"] = torch.cuda.max_memory_allocated() / 1024**3
        results[name]["gpu"] = torch.cuda.get_device_name(0)

    print(f"\nSplit : {args.split} | {len(samples)} tickets | appareil : {device}")
    print(json.dumps(results, indent=2))
    (OUTPUT_DIR / f"comparaison_resume_{name}_{args.split}.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
