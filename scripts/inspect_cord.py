
from datasets import load_dataset
import json
import pandas as pd

# 1. Chargement du dataset
dataset = load_dataset("naver-clova-ix/cord-v2")

# 2. Analyse des splits
print("=== DATASET ===")
for split in dataset:
    print(f"{split}: {len(dataset[split])} exemples")

# 3. Analyse des annotations
train = dataset["train"]

nb_articles = []
missing_values = {
    "menu": 0,
    "subtotal": 0,
    "total": 0
}

for example in train:
    annotation = json.loads(example["ground_truth"])
    data = annotation["gt_parse"]

    # Nombre d'articles
    articles = data.get("menu", [])
    nb_articles.append(len(articles))

    # Vérification des champs
    if not articles:
        missing_values["menu"] += 1

    if not data.get("sub_total"):
        missing_values["subtotal"] += 1

    if not data.get("total"):
        missing_values["total"] += 1

# 4. Statistiques
df = pd.DataFrame({
    "nb_articles": nb_articles
})

print("\n=== STATISTIQUES ARTICLES ===")
print(df.describe())

print("\n=== VALEURS MANQUANTES ===")
print(missing_values)

# 5. Examiner trois tickets
print("\n=== EXEMPLES ===")

for i in range(3):
    annotation = json.loads(train[i]["ground_truth"])
    data = annotation["gt_parse"]

    print(f"\nTicket {i}")
    print("Articles :", len(data.get("menu", [])))
    print("Total :", data.get("total"))
