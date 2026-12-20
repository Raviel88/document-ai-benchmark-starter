
import pytesseract
from PIL import Image
from datasets import load_dataset

# Configuration de Tesseract
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

# Chargement du dataset
print("Chargement de CORD-v2...")
dataset = load_dataset("naver-clova-ix/cord-v2")

# Sélection d'un ticket
example = dataset["test"][0]
image = example["image"]

# Reconnaissance du texte
print("Analyse du ticket...")
text = pytesseract.image_to_string(
    image,
    lang="eng"
)

# Affichage du résultat
print("\n========== TEXTE RECONNU PAR TESSERACT ==========\n")
print(text)

print("\n========== INFORMATIONS ==========")
print("Dimensions de l'image :", image.size)
print("Nombre de caractères reconnus :", len(text))
