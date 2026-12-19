import base64
import html
import io
import json
from pathlib import Path

from datasets import load_dataset

DATASET_NAME = "naver-clova-ix/cord-v2"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DETAILS_PATH = PROJECT_ROOT / "reports" / "results" / "evaluation_details.json"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "error_analysis"
OUTPUT_HTML = OUTPUT_DIR / "index.html"
MAX_DOCUMENTS = 8


def get_errors(record):
    return record.get("normalized_comparison", {}).get("errors", [])


def select_documents(records, limit=MAX_DOCUMENTS):
    """Sélectionne des exemples représentatifs de plusieurs types d'erreurs."""
    selected = []

    def add_best(predicate, count):
        candidates = [r for r in records if predicate(r) and get_errors(r)]
        candidates.sort(
            key=lambda r: (
                r.get("normalized_comparison", {}).get("f1", 1),
                -len(get_errors(r)),
            )
        )
        for record in candidates:
            doc_id = record["document"]
            if doc_id not in selected:
                selected.append(doc_id)
                if sum(1 for _ in selected) >= limit:
                    return
                count -= 1
                if count <= 0:
                    return

    # Cas globalement difficiles.
    add_best(lambda r: True, 3)
    # Erreurs de structure : sous-articles ou articles ajoutés/supprimés.
    add_best(
        lambda r: any(
            ".sub" in e.get("field", "") or "extra_" in e.get("field", "")
            for e in get_errors(r)
        ),
        3,
    )
    # Erreurs de reconnaissance des noms et des montants.
    add_best(
        lambda r: any(
            e.get("field", "").split(".")[-1].split("[")[0] in {"nm", "price", "unitprice", "cnt"}
            for e in get_errors(r)
        ),
        3,
    )

    return selected[:limit]


def image_to_data_uri(image):
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def pretty_json(value):
    return html.escape(json.dumps(value, ensure_ascii=False, indent=2))


def build_card(record, image):
    doc_id = record["document"]
    comparison = record.get("normalized_comparison", {})
    strict = record.get("strict_comparison", {})
    errors = get_errors(record)
    image_uri = image_to_data_uri(image)

    error_rows = []
    for error in errors:
        error_rows.append(
            "<tr>"
            f"<td><code>{html.escape(str(error.get('field', '')))}</code></td>"
            f"<td>{html.escape(str(error.get('error', '')))}</td>"
            f"<td><pre>{html.escape(json.dumps(error.get('expected'), ensure_ascii=False))}</pre></td>"
            f"<td><pre>{html.escape(json.dumps(error.get('predicted'), ensure_ascii=False))}</pre></td>"
            "</tr>"
        )

    return f"""
    <section class="card">
      <h2>Document {doc_id}</h2>
      <p class="metrics">F1 strict : {strict.get('f1', 0):.1%} &nbsp;|&nbsp;
         F1 normalisé : {comparison.get('f1', 0):.1%} &nbsp;|&nbsp;
         Erreurs normalisées : {len(errors)}</p>
      <h3>Ticket original</h3>
      <img class="ticket" src="{image_uri}" alt="Ticket {doc_id}">
      <h3>Comparaison des erreurs</h3>
      <div class="table-wrap"><table>
        <thead><tr><th>Champ</th><th>Type d'erreur</th><th>Attendu</th><th>Prédit</th></tr></thead>
        <tbody>{''.join(error_rows) if error_rows else '<tr><td colspan="4">Aucune erreur</td></tr>'}</tbody>
      </table></div>
      <div class="json-grid">
        <div><h3>Annotation attendue</h3><pre>{pretty_json(record.get('expected', {}))}</pre></div>
        <div><h3>Prédiction Donut</h3><pre>{pretty_json(record.get('predicted', {}))}</pre></div>
      </div>
    </section>
    """


def main():
    if not DETAILS_PATH.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {DETAILS_PATH}\n"
            "Lance d'abord src/evaluation/evaluate.py pour générer evaluation_details.json."
        )

    with DETAILS_PATH.open("r", encoding="utf-8") as file:
        records = json.load(file)

    selected_ids = select_documents(records)
    print("Documents sélectionnés :", selected_ids)

    print("Chargement du split test CORD-v2...")
    dataset = load_dataset(DATASET_NAME, split="test")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cards = []
    records_by_id = {record["document"]: record for record in records}

    for doc_id in selected_ids:
        if doc_id >= len(dataset):
            print(f"Document {doc_id} ignoré : index hors limites.")
            continue
        cards.append(build_card(records_by_id[doc_id], dataset[doc_id]["image"]))

    page = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Analyse des erreurs Donut - CORD-v2</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 0; padding: 24px; background: #f4f5f7; color: #202124; }}
main {{ max-width: 1500px; margin: auto; }}
h1 {{ margin-bottom: 8px; }}
.intro {{ color: #555; margin-bottom: 28px; }}
.card {{ background: white; border: 1px solid #ddd; border-radius: 10px; padding: 22px; margin: 24px 0; }}
.metrics {{ font-weight: bold; color: #444; }}
.ticket {{ display: block; max-width: min(100%, 620px); max-height: 700px; object-fit: contain; border: 1px solid #ddd; background: #fafafa; padding: 8px; }}
.table-wrap {{ overflow-x: auto; }}
table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; vertical-align: top; }}
th {{ background: #f0f1f3; }}
pre {{ white-space: pre-wrap; overflow-wrap: anywhere; background: #f7f7f8; padding: 12px; border-radius: 6px; font-size: 12px; }}
td pre {{ margin: 0; background: transparent; padding: 0; }}
.json-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }}
.json-grid pre {{ max-height: 600px; overflow: auto; }}
code {{ overflow-wrap: anywhere; }}
@media (max-width: 800px) {{ .json-grid {{ grid-template-columns: 1fr; }} body {{ padding: 12px; }} }}
</style>
</head>
<body><main>
<h1>Analyse des erreurs — Donut / CORD-v2</h1>
<p class="intro">Sélection automatique de {len(cards)} tickets représentatifs : faibles scores, erreurs de structure et erreurs sur les champs nm, price, unitprice et cnt. Les images proviennent du split test du dataset.</p>
{''.join(cards)}
</main></body></html>"""

    OUTPUT_HTML.write_text(page, encoding="utf-8")
    print(f"Rapport créé : {OUTPUT_HTML}")
    print("Ouvre index.html dans ton navigateur pour examiner les tickets.")


if __name__ == "__main__":
    main()
