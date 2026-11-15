
from datasets import load_dataset

# 1. Charger le dataset
dataset = load_dataset("naver-clova-ix/cord-v2")

# 2. Afficher les splits
print(dataset)

# 3. Afficher les colonnes
print(dataset["train"].column_names)

# 4. Afficher le premier exemple
example = dataset["train"][0]

print("\nColonnes disponibles :", example.keys())
print("\nAnnotations :")
print(example["ground_truth"])

# 5. Afficher l'image
image = example["image"]
print("\nTaille de l'image :", image.size)

image.show()
