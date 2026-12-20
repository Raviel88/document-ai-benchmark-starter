
import json
from datasets import load_dataset

dataset = load_dataset("naver-clova-ix/cord-v2")
example = dataset["test"][0]

annotation = json.loads(example["ground_truth"])

print("STRUCTURE DES ANNOTATIONS :")
print(json.dumps(annotation, indent=2, ensure_ascii=False)[:12000])
