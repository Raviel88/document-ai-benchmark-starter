
import json
import re
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import pytesseract
from datasets import load_dataset
from pytesseract import Output


# ============================================================
# CONFIGURATION
# ============================================================

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

MODEL_LANGUAGE = "eng"
OCR_CONFIG = "--psm 3"
N_TICKETS = 20

OUTPUT_DIR = Path("reports/results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# EXTRACTION DES MONTANTS
# ============================================================

def extract_amounts(text):
    pattern = r"[-]?\s*[^0-9\s.,-]*\s*\d[\d,.]*"
    matches = re.findall(pattern, text)

    amounts = []

    for match in matches:
        cleaned = match.strip()
        cleaned = re.sub(r"^[^0-9-]+", "", cleaned)
        cleaned = cleaned.replace(" ", "")

        if re.search(r"\d", cleaned):
            amounts.append(cleaned)

    return amounts

def preprocess_image(image, method):
    """
    Applique un prétraitement à l'image avant Tesseract.
    """

    # Conversion PIL -> tableau OpenCV
    image_array = np.array(image.convert("RGB"))

    # Passage en niveaux de gris
    gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)

    # Agrandissement x2
    resized = cv2.resize(
        gray,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC
    )

    if method == "resize":
        processed = resized

    elif method == "clahe":

        # Amélioration locale du contraste
        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        processed = clahe.apply(resized)

        # Réduction légère du bruit
        processed = cv2.medianBlur(processed, 3)


    else:
        raise ValueError(f"Méthode inconnue : {method}")

    return Image.fromarray(processed)


# ============================================================
# RECONSTRUCTION DES LIGNES
# ============================================================


def reconstruct_lines(image, preprocessing="resize"):

    processed_image = preprocess_image(image, preprocessing)

    data = pytesseract.image_to_data(
        processed_image,
        lang=MODEL_LANGUAGE,
        config=OCR_CONFIG,
        output_type=Output.DICT
    )

    grouped_lines = {}

    for i, text in enumerate(data["text"]):

        text = text.strip()

        if not text:
            continue

        # Identifiant unique de la ligne Tesseract
        line_id = (
            data["page_num"][i],
            data["block_num"][i],
            data["par_num"][i],
            data["line_num"][i]
        )

        word = {
            "text": text,
            "x": data["left"][i],
            "y": data["top"][i],
            "width": data["width"][i],
            "height": data["height"][i],
            "confidence": float(data["conf"][i])
        }

        if line_id not in grouped_lines:
            grouped_lines[line_id] = []

        grouped_lines[line_id].append(word)

    lines = []

    for words in grouped_lines.values():

        words.sort(key=lambda word: word["x"])

        average_y = sum(
            word["y"] for word in words
        ) / len(words)

        lines.append({
            "y": average_y,
            "words": words
        })

    lines.sort(key=lambda line: line["y"])

    return lines

# ============================================================
# EXTRACTION STRUCTUREE
# ============================================================

def extract_ticket(image, preprocessing="resize"):

    lines = reconstruct_lines(image, preprocessing)

    result = {
        "menu": [],
        "sub_total": {},
        "total": {}
    }

    # Première ligne : numéro et nom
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
            item = {"nm": first_text}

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

    if item:
        result["menu"].append(item)

    # Totaux
    for line in lines:

        line_text = " ".join(
            word["text"] for word in line["words"]
        )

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

    return result


# ============================================================
# NORMALISATION ET COMPARAISON
# ============================================================

def normalize_value(value):

    if value is None:
        return ""

    return " ".join(str(value).casefold().split())


def normalize_menu(menu):

    if isinstance(menu, dict):
        return [menu]

    if isinstance(menu, list):
        return menu

    return []


def flatten_object(obj, prefix=""):

    flattened = {}

    if isinstance(obj, dict):

        for key, value in obj.items():

            new_prefix = f"{prefix}.{key}" if prefix else key

            flattened.update(
                flatten_object(value, new_prefix)
            )

    elif isinstance(obj, list):

        for index, value in enumerate(obj):

            new_prefix = f"{prefix}[{index}]"

            flattened.update(
                flatten_object(value, new_prefix)
            )

    else:
        flattened[prefix] = normalize_value(obj)

    return flattened


def flatten_ticket(data):

    flattened = {}

    # Comparaison des menus par numéro d'article si disponible
    menu = normalize_menu(data.get("menu", []))

    for index, item in enumerate(menu):

        if not isinstance(item, dict):
            continue

        number = item.get("num")

        if number is not None:
            prefix = f"menu[num={normalize_value(number)}]"
        else:
            prefix = f"menu[index={index}]"

        flattened.update(flatten_object(item, prefix))

    # Comparaison des autres sections
    for section in ["sub_total", "total"]:

        if section in data:
            flattened.update(
                flatten_object(data[section], section)
            )

    return flattened


def compare_tickets(reference, prediction):

    ref = flatten_ticket(reference)
    pred = flatten_ticket(prediction)

    common_keys = set(ref) & set(pred)

    correct = 0

    for key in common_keys:
        if ref[key] == pred[key]:
            correct += 1

    incorrect = sum(
        1 for key in common_keys
        if ref[key] != pred[key]
    )

    missing = len(set(ref) - set(pred))
    extra = len(set(pred) - set(ref))

    return {
        "correct": correct,
        "incorrect": incorrect,
        "missing": missing,
        "extra": extra,
        "reference_fields": len(ref),
        "predicted_fields": len(pred)
    }

# ============================================================
# EVALUATION DES TROIS PRETRAITEMENTS
# ============================================================

print("Chargement du dataset CORD-v2...")

dataset = load_dataset("naver-clova-ix/cord-v2")
test_dataset = dataset["test"]

number_to_evaluate = min(N_TICKETS, len(test_dataset))

methods = ["resize","clahe"]

global_results = []

for method in methods:

    print(f"\n========== METHODE : {method.upper()} ==========\n")

    results = []

    total_correct = 0
    total_incorrect = 0
    total_missing = 0
    total_extra = 0

    for index in range(number_to_evaluate):

        example = test_dataset[index]

        ground_truth_data = json.loads(example["ground_truth"])
        reference = ground_truth_data["gt_parse"]

        prediction = extract_ticket(
            example["image"],
            preprocessing=method
        )

        comparison = compare_tickets(reference, prediction)

        total_correct += comparison["correct"]
        total_incorrect += comparison["incorrect"]
        total_missing += comparison["missing"]
        total_extra += comparison["extra"]

        results.append({
            "ticket": index + 1,
            **comparison,
            "prediction": prediction
        })

        print(
            f"Ticket {index + 1:02d}/{number_to_evaluate} | "
            f"Corrects: {comparison['correct']} | "
            f"Incorrects: {comparison['incorrect']} | "
            f"Manquants: {comparison['missing']} | "
            f"Supplementaires: {comparison['extra']}"
        )

    total_compared = (
        total_correct
        + total_incorrect
        + total_missing
        + total_extra
    )

    accuracy = (
        total_correct / total_compared
        if total_compared > 0 else 0
    )

    summary = {
        "method": method,
        "tickets_evaluated": number_to_evaluate,
        "correct_fields": total_correct,
        "incorrect_fields": total_incorrect,
        "missing_fields": total_missing,
        "extra_fields": total_extra,
        "field_accuracy": accuracy
    }

    global_results.append(summary)

    # Sauvegarde des résultats de chaque méthode
    with open(
        OUTPUT_DIR / f"tesseract_{method}_details.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    with open(
        OUTPUT_DIR / f"tesseract_{method}_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4, ensure_ascii=False)

    print(f"\nExactitude {method} : {accuracy:.2%}")


# ============================================================
# COMPARAISON FINALE
# ============================================================

print("\n========== COMPARAISON FINALE ==========\n")

for result in global_results:

    print(
        f"{result['method']:12} | "
        f"Exactitude : {result['field_accuracy']:.2%} | "
        f"Corrects : {result['correct_fields']} | "
        f"Incorrects : {result['incorrect_fields']} | "
        f"Manquants : {result['missing_fields']} | "
        f"Supplementaires : {result['extra_fields']}"
    )

with open(
    OUTPUT_DIR / "tesseract_preprocessing_comparison.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(global_results, file, indent=4, ensure_ascii=False)

print("\nComparaison enregistrée.")

# ============================================================
# SAUVEGARDE
# ============================================================

summary_path = OUTPUT_DIR / "tesseract_extractor_summary.json"
details_path = OUTPUT_DIR / "tesseract_extractor_details.json"
csv_path = OUTPUT_DIR / "tesseract_extractor_results.csv"

with open(summary_path, "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4, ensure_ascii=False)

with open(details_path, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4, ensure_ascii=False)

with open(csv_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "ticket",
            "correct",
            "incorrect",
            "missing",
            "extra",
            "reference_fields",
            "predicted_fields"
        ]
    )

    writer.writeheader()

    for result in results:

        row = {
            key: value
            for key, value in result.items()
            if key != "prediction"
        }

        writer.writerow(row)

print("\nFichiers enregistrés :")
print(summary_path)
print(details_path)
print(csv_path)
