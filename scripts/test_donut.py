
import torch
import re
import json

from datasets import load_dataset
from transformers import DonutProcessor, VisionEncoderDecoderModel

# 1. Configuration
MODEL_NAME = "naver-clova-ix/donut-base-finetuned-cord-v2"

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Device :", device)

# 2. Charger le dataset
dataset = load_dataset("naver-clova-ix/cord-v2")

# On prend un ticket du jeu de test
example = dataset["test"][0]
image = example["image"]

# 3. Charger le processor et le modèle
print("Chargement du modèle...")

processor = DonutProcessor.from_pretrained(MODEL_NAME)
model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)

model.to(device)
model.eval()

# 4. Préparer l'image et le prompt
pixel_values = processor(
    image,
    return_tensors="pt"
).pixel_values.to(device)

task_prompt = "<s_cord-v2>"

decoder_input_ids = processor.tokenizer(
    task_prompt,
    add_special_tokens=False,
    return_tensors="pt"
).input_ids.to(device)

# 5. Générer les prédictions
print("Analyse du ticket...")

with torch.no_grad():
    outputs = model.generate(
        pixel_values,
        decoder_input_ids=decoder_input_ids,
        max_length=model.decoder.config.max_position_embeddings,
        pad_token_id=processor.tokenizer.pad_token_id,
        eos_token_id=processor.tokenizer.eos_token_id,
        use_cache=True,
        bad_words_ids=[
            [processor.tokenizer.unk_token_id]
        ],
        return_dict_in_generate=True
    )

# 6. Convertir la sortie en JSON
sequence = processor.batch_decode(
    outputs.sequences
)[0]

sequence = sequence.replace(
    processor.tokenizer.eos_token, ""
)

sequence = sequence.replace(
    processor.tokenizer.pad_token, ""
)

sequence = re.sub(
    r"<.*?>",
    "",
    sequence,
    count=1
).strip()

prediction = processor.token2json(sequence)

# 7. Afficher les résultats
print("\n=== PREDICTION DONUT ===")
print(prediction)

# 8. Comparaison avec la vérité terrain
ground_truth = json.loads(
    example["ground_truth"]
)["gt_parse"]

print("\n=== VERITE TERRAIN ===")
print(json.dumps(
    ground_truth,
    indent=4,
    ensure_ascii=False
))

print("\n=== COMPARAISON DES CHAMPS ===")

for section in ["menu", "sub_total", "total"]:
    print(f"\n{section.upper()}")

    expected = ground_truth.get(section, {})
    predicted = prediction.get(section, {})

    print("Attendu :", expected)
    print("Prédit  :", predicted)

print("\n=== GPU ===")
if torch.cuda.is_available():
    print("GPU :", torch.cuda.get_device_name(0))
    print(
        "VRAM utilisée :",
        round(torch.cuda.memory_allocated() / 1024**3, 2),
        "GB"
    )
