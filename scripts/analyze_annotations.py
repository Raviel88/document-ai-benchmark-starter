
from datasets import load_dataset
from collections import Counter
import json

dataset = load_dataset("naver-clova-ix/cord-v2")
train = dataset["train"]

root_keys = Counter()
menu_keys = Counter()
subtotal_keys = Counter()
total_keys = Counter()

menu_formats = Counter()
missing_menu_fields = Counter()

missing_subtotal = 0
missing_total = 0

for example in train:
    annotation = json.loads(example["ground_truth"])
    data = annotation["gt_parse"]

    root_keys.update(data.keys())

    # Normalisation temporaire pour analyser les deux formats
    menu = data.get("menu", [])

    if isinstance(menu, dict):
        menu_formats["dict"] += 1
        articles = [menu]

    elif isinstance(menu, list):
        menu_formats["list"] += 1
        articles = menu

    else:
        menu_formats[type(menu).__name__] += 1
        articles = []

    for article in articles:
        if not isinstance(article, dict):
            continue

        menu_keys.update(article.keys())

        for field in ["nm", "cnt", "price"]:
            if not article.get(field):
                missing_menu_fields[field] += 1

    # Sous-total
    subtotal = data.get("sub_total")

    if not subtotal:
        missing_subtotal += 1
    elif isinstance(subtotal, dict):
        subtotal_keys.update(subtotal.keys())

    # Total
    total = data.get("total")

    if not total:
        missing_total += 1
    elif isinstance(total, dict):
        total_keys.update(total.keys())

print("\n=== STRUCTURE GENERALE ===")
print(root_keys)

print("\n=== FORMATS DE MENU ===")
print(menu_formats)

print("\n=== CHAMPS DES ARTICLES ===")
print(menu_keys)

print("\n=== CHAMPS DES SOUS-TOTAUX ===")
print(subtotal_keys)

print("\n=== CHAMPS DES TOTAUX ===")
print(total_keys)

print("\n=== CHAMPS MANQUANTS DANS LES ARTICLES ===")
print(missing_menu_fields)

print("\n=== SECTIONS ABSENTES ===")
print("Sous-totaux :", missing_subtotal)
print("Totaux :", missing_total)
