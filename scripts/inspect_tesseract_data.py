
import pytesseract
from datasets import load_dataset
from pytesseract import Output

# Configuration
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

# Chargement du dataset
print("Chargement de CORD-v2...")
dataset = load_dataset("naver-clova-ix/cord-v2")

# Sélection du premier ticket
example = dataset["test"][0]
image = example["image"]

# Reconnaissance avec coordonnées
data = pytesseract.image_to_data(
    image,
    lang="eng",
    config="--psm 3",
    output_type=Output.DICT
)

print("\n========== RESULTATS TESSERACT ==========\n")

for i in range(len(data["text"])):

    word = data["text"][i].strip()

    if not word:
        continue

    confidence = data["conf"][i]

    print(
        f"Texte: {word:<20} "
        f"Confiance: {confidence:<6} "
        f"X: {data['left'][i]:<4} "
        f"Y: {data['top'][i]:<4} "
        f"Ligne: {data['line_num'][i]}"
    )


# ============================================================
# RECONSTRUCTION DES LIGNES
# ============================================================

words = []

for i in range(len(data["text"])):

    text = data["text"][i].strip()

    if not text:
        continue

    words.append({
        "text": text,
        "x": data["left"][i],
        "y": data["top"][i],
        "confidence": data["conf"][i]
    })


# Tri vertical
words.sort(key=lambda word: word["y"])

lines = []

for word in words:

    matching_line = None

    for line in lines:

        if abs(word["y"] - line["y"]) <= 12:
            matching_line = line
            break

    if matching_line is None:

        lines.append({
            "y": word["y"],
            "words": [word]
        })

    else:
        matching_line["words"].append(word)


# Tri horizontal et affichage
lines.sort(key=lambda line: line["y"])

print("\n========== LIGNES RECONSTRUITES ==========\n")

for line in lines:

    line["words"].sort(key=lambda word: word["x"])

    text = " ".join(
        word["text"] for word in line["words"]
    )

    print(f"Y={line['y']:>3} : {text}")
