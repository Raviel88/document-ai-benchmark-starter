
import json
import re
import pytesseract

from datasets import load_dataset
from pytesseract import Output


def extract_amounts(text):
    """
    Extrait les montants en tolérant certains caractères
    OCR parasites devant les nombres.
    """

    pattern = r"[-]?\s*[^0-9\s.,-]*\s*\d[\d,.]*"

    matches = re.findall(pattern, text)

    amounts = []

    for match in matches:

        cleaned = match.strip()

        cleaned = re.sub(
            r"^[^0-9-]+",
            "",
            cleaned
        )

        cleaned = cleaned.replace(" ", "")

        if re.search(r"\d", cleaned):
            amounts.append(cleaned)

    return amounts


def find_amount_near_label(label_line, all_lines, max_distance=30):
    """
    Recherche un montant situé à droite d'un libellé,
    sur la même ligne ou dans une ligne proche.
    """

    label_words = label_line["words"]

    label_x = min(word["x"] for word in label_words)
    label_y = label_line["y"]

    candidates = []

    for line in all_lines:

        for word in line["words"]:

            # Recherche à droite du libellé
            if word["x"] <= label_x:
                continue

            # Recherche dans une zone verticale proche
            distance = abs(word["y"] - label_y)

            if distance > max_distance:
                continue

            # Vérification qu'il s'agit d'un montant
            if re.search(r"\d", word["text"]):

                candidates.append({
                    "text": word["text"],
                    "distance": distance,
                    "x": word["x"]
                })

    if not candidates:
        return None

    # Priorité au montant verticalement le plus proche
    candidates.sort(key=lambda item: item["distance"])

    return candidates[0]["text"]



# Configuration
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

# Chargement du ticket
dataset = load_dataset("naver-clova-ix/cord-v2")
image = dataset["test"][0]["image"]

# OCR avec coordonnées
data = pytesseract.image_to_data(
    image,
    lang="eng",
    config="--psm 3",
    output_type=Output.DICT
)


# ============================================================
# RECONSTRUCTION DES LIGNES
# ============================================================

words = []

for i, text in enumerate(data["text"]):

    text = text.strip()

    if not text:
        continue

    words.append({
        "text": text,
        "x": data["left"][i],
        "y": data["top"][i],
        "width": data["width"][i],
        "height": data["height"][i],
        "confidence": float(data["conf"][i])
    })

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

lines.sort(key=lambda line: line["y"])

for line in lines:
    line["words"].sort(key=lambda word: word["x"])

print("\n========== DETAIL DES LIGNES ==========\n")

for line in lines:

    print(f"\nLigne Y={line['y']}")

    for word in line["words"]:

        print(
            f"Texte: {word['text']:<15} "
            f"X: {word['x']:<4} "
            f"Y: {word['y']:<4} "
            f"Confiance: {word['confidence']}"
        )


# ============================================================
# EXTRACTION STRUCTUREE
# ============================================================

result = {
    "menu": [],
    "sub_total": {},
    "total": {}
}

# Première ligne : numéro et nom de l'article
if lines:

    first_line = lines[0]["words"]
    first_text = " ".join(w["text"] for w in first_line)

    number_match = re.search(r"\b\d{5,}\b", first_text)

    if number_match:
        item_number = number_match.group()
        item_name = first_text.replace(item_number, "").strip()

        item = {
            "num": item_number,
            "nm": item_name
        }

    else:
        item = {
            "nm": first_text
        }

else:
    item = {}


# Deuxième ligne : quantité et montants
if len(lines) > 1:

    second_line = lines[1]["words"]

    if second_line:
        item["cnt"] = second_line[0]["text"]

    amount_text = " ".join(
        word["text"] for word in second_line[1:]
    )

    amounts = extract_amounts(amount_text)

    if len(amounts) >= 1:
        item["price"] = amounts[0]

    if len(amounts) >= 2:
        item["itemsubtotal"] = amounts[1]

result["menu"].append(item)



# ============================================================
# EXTRACTION DES TOTAUX PAR PROXIMITE SPATIALE
# ============================================================

for line in lines:
    line_text = " ".join(word["text"] for word in line["words"])
    line_lower = line_text.lower()

    amounts = extract_amounts(line_text)

    if "subtotal" in line_lower:
        if amounts:
            result["sub_total"]["subtotal_price"] = amounts[-1]

    elif "tax" in line_lower:
        if amounts:
            result["sub_total"]["tax_price"] = amounts[-1]

    elif line_lower.startswith("total") and "disc" not in line_lower:
        if len(amounts) >= 2:
            result["total"]["menuqty_cnt"] = amounts[0]
            result["total"]["total_price"] = amounts[-1]
        elif amounts:
            result["total"]["total_price"] = amounts[-1]

# ============================================================
# AFFICHAGE
# ============================================================

print("\n========== JSON EXTRAIT ==========\n")
print(json.dumps(result, indent=4, ensure_ascii=False))
