import json
from pathlib import Path
from datasets import load_dataset

path = Path("reports/results/tesseract_parser_validation_psm4.json")
details = json.loads(path.read_text(encoding="utf-8"))
dataset = load_dataset("naver-clova-ix/cord-v2", split="validation")
out = Path("reports/results/echecs")
out.mkdir(parents=True, exist_ok=True)

failed = [i for i, d in enumerate(details) if len(d["lines"]) <= 1]
print(f"{len(failed)} tickets avec au plus une ligne lue")
for i in failed[:4]:
    dataset[i]["image"].convert("RGB").save(out / f"val_{i}.jpg")