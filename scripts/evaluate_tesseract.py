
import json
import csv
import time
import re
from pathlib import Path

import cv2
import numpy as np
import pytesseract

from PIL import Image
from datasets import load_dataset
from jiwer import cer, wer


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "naver-clova-ix/cord-v2"
NUMBER_OF_DOCUMENTS = 100

TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

OUTPUT_DIR = Path("reports/results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH




# ============================================================
# CONSTRUCTION DE LA REFERENCE TEXTUELLE
# ============================================================



def extract_reference(annotation):
    """
    Reconstruit le texte en utilisant les coordonnées spatiales.
    Regroupe les mots proches verticalement, puis les trie
    de gauche à droite.
    """

    words = []

    for line in annotation.get("valid_line", []):

        for word in line.get("words", []):

            text = word.get("text", "").strip()
            quad = word.get("quad", {})

            if not text:
                continue

            x = quad.get("x1")
            y = quad.get("y1")

            if x is None or y is None:
                continue

            words.append({
                "text": text,
                "x": x,
                "y": y
            })

    # Tri vertical initial
    words.sort(key=lambda word: word["y"])

    # Regroupement des mots par ligne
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

    # Tri horizontal dans chaque ligne
    lines.sort(key=lambda line: line["y"])

    result = []

    for line in lines:

        line["words"].sort(key=lambda word: word["x"])

        result.append(
            " ".join(word["text"] for word in line["words"])
        )

    return " ".join(result)


def clean_text(text):
    """Uniformise le texte avant comparaison."""

    text = text.casefold()

    # Uniformisation des séparateurs décimaux
    text = text.replace(",", ".")

    # Suppression des espaces multiples
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ============================================================
# PRETRAITEMENT IMAGE
# ============================================================

def preprocess_image(image):
    """Convertit l'image en niveaux de gris, agrandit et applique Otsu."""

    image_cv = cv2.cvtColor(
        np.array(image),
        cv2.COLOR_RGB2GRAY
    )

    enlarged = cv2.resize(
        image_cv,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC
    )

    _, threshold = cv2.threshold(
        enlarged,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return Image.fromarray(threshold)


# ============================================================
# EVALUATION
# ============================================================

def main():

    print("Chargement de CORD-v2...")
    dataset = load_dataset(MODEL_NAME)

    test_dataset = dataset["test"].select(
        range(min(NUMBER_OF_DOCUMENTS, len(dataset["test"])))
    )

    configurations = {
        "standard_psm3": {
            "psm": 3,
            "preprocess": False
        },
        "ticket_psm6": {
            "psm": 6,
            "preprocess": False
        },
        "preprocessed_psm6": {
            "psm": 6,
            "preprocess": True
        }
    }

    results = []

    for config_name, config in configurations.items():

        print(f"\nEvaluation : {config_name}")

        total_time = 0
        total_cer = 0
        total_wer = 0
        all_references = []
        all_predictions = []

        for index, example in enumerate(test_dataset):

            image = example["image"]

            reference = extract_reference(
                json.loads(example["ground_truth"])
            )

            if config["preprocess"]:
                image = preprocess_image(image)

            start = time.perf_counter()

            prediction = pytesseract.image_to_string(
                image,
                lang="eng",
                config=f'--psm {config["psm"]}'
            )

            elapsed = time.perf_counter() - start
            total_time += elapsed

            reference_clean = clean_text(reference)
            prediction_clean = clean_text(prediction)

            document_cer = cer(
                reference_clean,
                prediction_clean
            )

            document_wer = wer(
                reference_clean,
                prediction_clean
            )

            all_references.append(reference_clean)
            all_predictions.append(prediction_clean)

            total_cer += document_cer
            total_wer += document_wer

            results.append({
                "document": index,
                "configuration": config_name,
                "cer": document_cer,
                "wer": document_wer,
                "time_seconds": elapsed,
                "reference": reference,
                "prediction": prediction
            })

            if (index + 1) % 10 == 0:
                print(f"Documents traites : {index + 1}/"
                      f"{len(test_dataset)}")

        count = len(test_dataset)

        # Calcul des scores globaux sur l'ensemble des documents
        global_reference = " ".join(all_references)
        global_prediction = " ".join(all_predictions)

        global_cer = cer(global_reference, global_prediction)
        global_wer = wer(global_reference, global_prediction)

        summary = {
            "configuration": config_name,
            "documents": count,
            "average_cer": total_cer / count,
            "average_wer": total_wer / count,
            "total_time_seconds": total_time,
            "average_time_seconds": total_time / count,
            "global_cer": global_cer,
            "global_wer": global_wer
        }

        print("\nRésultats :")
        print(json.dumps(summary, indent=4))

        with open(
            OUTPUT_DIR / f"tesseract_{config_name}_summary.json",
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(summary, file, indent=4, ensure_ascii=False)

    # Export des résultats détaillés
    csv_path = OUTPUT_DIR / "tesseract_evaluation_details.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    print("\nEvaluation terminée.")
    print("Résultats détaillés :", csv_path)


if __name__ == "__main__":
    main()
