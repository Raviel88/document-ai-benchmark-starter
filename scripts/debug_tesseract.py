
import cv2
import numpy as np
import pytesseract

from PIL import Image, ImageDraw
from datasets import load_dataset
from pytesseract import Output

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

dataset = load_dataset("naver-clova-ix/cord-v2")

# Tickets 2, 5 et 15
ticket_indices = [1, 4, 14]

for index in ticket_indices:

    image = dataset["test"][index]["image"]

    # Prétraitement actuel
    gray = cv2.cvtColor(
        np.array(image.convert("RGB")),
        cv2.COLOR_RGB2GRAY
    )

    resized = cv2.resize(
        gray,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC
    )

    processed = Image.fromarray(resized)

    data = pytesseract.image_to_data(
        processed,
        lang="eng",
        config="--psm 3",
        output_type=Output.DICT
    )

    # Image annotée
    annotated = processed.convert("RGB")
    draw = ImageDraw.Draw(annotated)

    print("\n========== TEXTE OCR BRUT ==========\n")

    print(
        pytesseract.image_to_string(
            processed,
            lang="eng",
            config="--psm 3"
        )
    )

    print(f"\n========== TICKET {index + 1} ==========")

    detected_words = 0

    for i, text in enumerate(data["text"]):

        text = text.strip()

        if not text:
            continue

        confidence = float(data["conf"][i])

        x = data["left"][i]
        y = data["top"][i]
        w = data["width"][i]
        h = data["height"][i]

        print(
            f"Texte: {text:25} "
            f"X:{x:4} Y:{y:4} "
            f"Confiance:{confidence:6.1f}"
        )

        draw.rectangle(
            (x, y, x + w, y + h),
            outline="red",
            width=2
        )

        detected_words += 1

    print("Nombre de mots détectés :", detected_words)

    annotated.save(
        f"reports/results/debug_ticket_{index + 1}.png"
    )

    print(
        f"Image sauvegardée : "
        f"debug_ticket_{index + 1}.png"
    )
