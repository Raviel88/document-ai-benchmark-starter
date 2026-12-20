
import pytesseract
import cv2
import numpy as np

from PIL import Image
from datasets import load_dataset

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

# Chargement d'un ticket
dataset = load_dataset("naver-clova-ix/cord-v2")
image = dataset["test"][0]["image"]

# Conversion en tableau OpenCV
image_cv = cv2.cvtColor(
    np.array(image),
    cv2.COLOR_RGB2BGR
)

# Prétraitement
gray = cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY)

enlarged = cv2.resize(
    gray,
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

# Configurations à comparer
configurations = {
    "Standard PSM 3": (image, "--psm 3"),
    "Ticket PSM 6": (image, "--psm 6"),
    "Pretraitement PSM 6": (
        Image.fromarray(threshold),
        "--psm 6"
    )
}

for name, (img, config) in configurations.items():
    result = pytesseract.image_to_string(
        img,
        lang="eng",
        config=config
    )

    print(f"\n========== {name} ==========\n")
    print(result)
