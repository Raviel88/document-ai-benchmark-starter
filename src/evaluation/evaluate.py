import csv
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
from datasets import load_dataset
from scipy.optimize import linear_sum_assignment
from transformers import DonutProcessor, VisionEncoderDecoderModel


# Configuration
MODEL_NAME = "naver-clova-ix/donut-base-finetuned-cord-v2"
DATASET_NAME = "naver-clova-ix/cord-v2"
MAX_LENGTH = 512

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "reports" / "results"


def normalize_menu(data):
    """Uniformise le format du menu sans supprimer de champ."""
    data = data.copy()
    if isinstance(data.get("menu"), dict):
        data["menu"] = [data["menu"]]
    return data


def normalize_value(value):
    """Ignore certaines différences de casse, d'espaces et de séparateurs."""
    if not isinstance(value, str):
        return value

    value = value.strip()
    value = re.sub(r"\s+", " ", value)
    value = value.casefold()

    # Harmonise les séparateurs des nombres avec groupement de milliers.
    # Limite : selon le contexte/locale, 1.234 peut aussi représenter un décimal.
    if re.fullmatch(r"-?\d{1,3}(?:[.,]\d{3})+", value):
        value = value.replace(".", "").replace(",", "")

    return value


def get_field_name(path):
    """Retourne le nom du champ sans les indices de listes."""
    clean_path = re.sub(r"\[[^\]]*\]", "", path)
    field = clean_path.split(".")[-1] if clean_path else "_root"
    return field or "_root"


def add_field_metric(metrics, field, tp=0, fp=0, fn=0):
    """Ajoute des compteurs pour un champ donné."""
    if field not in metrics:
        metrics[field] = {"tp": 0, "fp": 0, "fn": 0}
    metrics[field]["tp"] += tp
    metrics[field]["fp"] += fp
    metrics[field]["fn"] += fn


def merge_field_metrics(destination, source):
    """Fusionne les métriques par champ d'un résultat enfant."""
    for field, values in source.items():
        add_field_metric(
            destination,
            field,
            tp=values["tp"],
            fp=values["fp"],
            fn=values["fn"],
        )


def count_leaves(data):
    """Compte les valeurs terminales d'une structure JSON."""
    if isinstance(data, dict):
        return sum(count_leaves(value) for value in data.values())
    if isinstance(data, list):
        return sum(count_leaves(value) for value in data)
    return 1


def compare_nodes(expected, predicted, path="", normalize=False):
    """Compare récursivement deux structures JSON et mesure chaque champ."""
    result = {
        "true_positive": 0,
        "false_positive": 0,
        "false_negative": 0,
        "errors": [],
        "exact_match": True,
        "field_metrics": {},
    }

    def add_missing(data, current_path, error_type):
        """Ajoute les erreurs liées à une valeur ou structure absente."""
        if isinstance(data, dict):
            for key, value in data.items():
                child_path = f"{current_path}.{key}" if current_path else key
                add_missing(value, child_path, error_type)
        elif isinstance(data, list):
            for i, value in enumerate(data):
                add_missing(value, f"{current_path}[{i}]", error_type)
        else:
            field = get_field_name(current_path)
            if error_type == "missing":
                result["false_negative"] += 1
                add_field_metric(result["field_metrics"], field, fn=1)
                result["errors"].append({
                    "field": current_path,
                    "expected": data,
                    "predicted": None,
                    "error": "Champ manquant",
                })
            else:
                result["false_positive"] += 1
                add_field_metric(result["field_metrics"], field, fp=1)
                result["errors"].append({
                    "field": current_path,
                    "expected": None,
                    "predicted": data,
                    "error": "Champ supplémentaire",
                })
            result["exact_match"] = False

    # Dictionnaires : comparaison champ par champ.
    if isinstance(expected, dict) and isinstance(predicted, dict):
        all_keys = set(expected) | set(predicted)
        for key in sorted(all_keys):
            child_path = f"{path}.{key}" if path else key
            if key not in predicted:
                add_missing(expected[key], child_path, "missing")
            elif key not in expected:
                add_missing(predicted[key], child_path, "extra")
            else:
                child = compare_nodes(
                    expected[key], predicted[key], child_path, normalize=normalize
                )
                for metric in ("true_positive", "false_positive", "false_negative"):
                    result[metric] += child[metric]
                result["errors"].extend(child["errors"])
                merge_field_metrics(result["field_metrics"], child["field_metrics"])
                if not child["exact_match"]:
                    result["exact_match"] = False

    # Listes : appariement optimal pour les listes d'objets.
    elif isinstance(expected, list) and isinstance(predicted, list):
        expected_are_dicts = bool(expected) and all(isinstance(x, dict) for x in expected)
        predicted_are_dicts = bool(predicted) and all(isinstance(x, dict) for x in predicted)

        if (expected_are_dicts and predicted_are_dicts) or (not expected and predicted_are_dicts) or (not predicted and expected_are_dicts):
            if expected and predicted:
                scores = []
                for expected_item in expected:
                    row = []
                    for predicted_item in predicted:
                        comparison = compare_nodes(
                            expected_item, predicted_item, normalize=normalize
                        )
                        score = (
                            comparison["true_positive"]
                            - comparison["false_positive"]
                            - comparison["false_negative"]
                        )
                        row.append(score)
                    scores.append(row)

                row_indices, col_indices = linear_sum_assignment(
                    [[-score for score in row] for row in scores]
                )
                matched_expected = set(row_indices)
                matched_predicted = set(col_indices)

                for i, j in zip(row_indices, col_indices):
                    child_path = f"{path}[{i}]"
                    child = compare_nodes(
                        expected[i], predicted[j], child_path, normalize=normalize
                    )
                    for metric in ("true_positive", "false_positive", "false_negative"):
                        result[metric] += child[metric]
                    result["errors"].extend(child["errors"])
                    merge_field_metrics(result["field_metrics"], child["field_metrics"])
                    if not child["exact_match"]:
                        result["exact_match"] = False

                for i, item in enumerate(expected):
                    if i not in matched_expected:
                        add_missing(item, f"{path}[{i}]", "missing")
                for j, item in enumerate(predicted):
                    if j not in matched_predicted:
                        add_missing(item, f"{path}[extra_{j}]", "extra")
            else:
                for i, item in enumerate(expected):
                    add_missing(item, f"{path}[{i}]", "missing")
                for j, item in enumerate(predicted):
                    add_missing(item, f"{path}[extra_{j}]", "extra")

        # Listes de valeurs simples : comparaison comme multiensembles.
        else:
            remaining = list(predicted)
            field = get_field_name(path)
            for i, value in enumerate(expected):
                matched_index = None
                for j, candidate in enumerate(remaining):
                    equal = (
                        normalize_value(value) == normalize_value(candidate)
                        if normalize else value == candidate
                    )
                    if equal:
                        matched_index = j
                        break

                if matched_index is not None:
                    remaining.pop(matched_index)
                    matched_count = count_leaves(value)
                    result["true_positive"] += matched_count
                    add_field_metric(result["field_metrics"], field, tp=matched_count)
                else:
                    add_missing(value, f"{path}[{i}]", "missing")

            for j, value in enumerate(remaining):
                add_missing(value, f"{path}[extra_{j}]", "extra")

    # Types différents : la valeur attendue manque et la prédiction est en trop.
    elif type(expected) != type(predicted):
        add_missing(expected, path, "missing")
        add_missing(predicted, path, "extra")

    # Valeurs scalaires.
    else:
        equal = (
            normalize_value(expected) == normalize_value(predicted)
            if normalize else expected == predicted
        )
        field = get_field_name(path)
        if equal:
            result["true_positive"] += 1
            add_field_metric(result["field_metrics"], field, tp=1)
        else:
            result["false_positive"] += 1
            result["false_negative"] += 1
            result["exact_match"] = False
            add_field_metric(result["field_metrics"], field, fp=1, fn=1)
            result["errors"].append({
                "field": path,
                "expected": expected,
                "predicted": predicted,
                "error": "Valeur incorrecte",
            })

    return result


def calculate_scores(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def format_field_metrics(field_metrics):
    """Calcule précision, rappel et F1 pour chaque champ."""
    formatted = {}
    for field in sorted(field_metrics):
        values = field_metrics[field]
        formatted[field] = calculate_scores(
            values["tp"], values["fp"], values["fn"]
        )
    return formatted


def compare_documents(expected, predicted, normalize=False):
    """Calcule les métriques globales et par champ pour un document."""
    comparison = compare_nodes(expected, predicted, normalize=normalize)
    scores = calculate_scores(
        comparison["true_positive"],
        comparison["false_positive"],
        comparison["false_negative"],
    )
    return {
        "exact_match": comparison["exact_match"],
        "true_positive": comparison["true_positive"],
        "false_positive": comparison["false_positive"],
        "false_negative": comparison["false_negative"],
        "precision": scores["precision"],
        "recall": scores["recall"],
        "f1": scores["f1"],
        "field_metrics": comparison["field_metrics"],
        "errors": comparison["errors"],
    }


def predict(image, processor, model, device):
    """Effectue une prédiction Donut sur une image."""
    pixel_values = processor(image, return_tensors="pt").pixel_values.to(device)
    task_prompt = "<s_cord-v2>"
    decoder_input_ids = processor.tokenizer(
        task_prompt, add_special_tokens=False, return_tensors="pt"
    ).input_ids.to(device)

    with torch.no_grad():
        outputs = model.generate(
            pixel_values,
            decoder_input_ids=decoder_input_ids,
            max_length=MAX_LENGTH,
            pad_token_id=processor.tokenizer.pad_token_id,
            eos_token_id=processor.tokenizer.eos_token_id,
            use_cache=True,
            bad_words_ids=[[processor.tokenizer.unk_token_id]],
        )

    sequence = processor.batch_decode(outputs)[0]
    sequence = sequence.replace(processor.tokenizer.eos_token, "")
    sequence = sequence.replace(processor.tokenizer.pad_token, "")
    sequence = re.sub(r"<.*?>", "", sequence, count=1).strip()
    return processor.token2json(sequence)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device :", device)

    print("\nChargement du dataset...")
    dataset = load_dataset(DATASET_NAME)
    test_dataset = dataset["test"]
    print("Nombre de documents :", len(test_dataset))

    print("\nChargement du modèle...")
    processor = DonutProcessor.from_pretrained(MODEL_NAME)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    results = []
    detailed_results = []
    total_tp = total_fp = total_fn = 0
    total_tp_norm = total_fp_norm = total_fn_norm = 0
    exact_matches = exact_matches_norm = 0
    total_time = 0
    field_metrics_strict = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    field_metrics_normalized = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    print("\nDébut de l'évaluation...\n")
    for index, example in enumerate(test_dataset):
        start_time = time.perf_counter()
        try:
            expected = json.loads(example["ground_truth"])["gt_parse"]
            expected = normalize_menu(expected)
            predicted = predict(example["image"], processor, model, device)
            predicted = normalize_menu(predicted)

            strict_comparison = compare_documents(expected, predicted, normalize=False)
            normalized_comparison = compare_documents(expected, predicted, normalize=True)
            status = "OK"
        except Exception as error:
            expected = {}
            predicted = {}
            strict_comparison = compare_documents({}, {})
            normalized_comparison = compare_documents({}, {})
            strict_comparison["exact_match"] = False
            normalized_comparison["exact_match"] = False
            status = f"ERROR: {str(error)}"

        if device == "cuda":
            torch.cuda.synchronize()
        elapsed_time = time.perf_counter() - start_time
        total_time += elapsed_time

        total_tp += strict_comparison["true_positive"]
        total_fp += strict_comparison["false_positive"]
        total_fn += strict_comparison["false_negative"]
        if strict_comparison["exact_match"]:
            exact_matches += 1

        total_tp_norm += normalized_comparison["true_positive"]
        total_fp_norm += normalized_comparison["false_positive"]
        total_fn_norm += normalized_comparison["false_negative"]
        if normalized_comparison["exact_match"]:
            exact_matches_norm += 1

        merge_field_metrics(field_metrics_strict, strict_comparison["field_metrics"])
        merge_field_metrics(field_metrics_normalized, normalized_comparison["field_metrics"])

        results.append({
            "document": index,
            "status": status,
            "strict_exact_match": strict_comparison["exact_match"],
            "strict_precision": strict_comparison["precision"],
            "strict_recall": strict_comparison["recall"],
            "strict_f1": strict_comparison["f1"],
            "normalized_exact_match": normalized_comparison["exact_match"],
            "normalized_precision": normalized_comparison["precision"],
            "normalized_recall": normalized_comparison["recall"],
            "normalized_f1": normalized_comparison["f1"],
            "time_seconds": round(elapsed_time, 3),
        })

        detailed_results.append({
            "document": index,
            "status": status,
            "expected": expected,
            "predicted": predicted,
            "strict_comparison": strict_comparison,
            "normalized_comparison": normalized_comparison,
        })

        if (index + 1) % 10 == 0:
            print(f"{index + 1}/{len(test_dataset)} documents traités")

    strict_scores = calculate_scores(total_tp, total_fp, total_fn)
    normalized_scores = calculate_scores(total_tp_norm, total_fp_norm, total_fn_norm)
    exact_match_rate = exact_matches / len(test_dataset)
    exact_match_rate_norm = exact_matches_norm / len(test_dataset)

    summary = {
        "documents": len(test_dataset),
        "exact_matches": exact_matches,
        "exact_match_rate": exact_match_rate,
        "precision_micro": strict_scores["precision"],
        "recall_micro": strict_scores["recall"],
        "f1_micro": strict_scores["f1"],
        "true_positive": total_tp,
        "false_positive": total_fp,
        "false_negative": total_fn,
        "total_time_seconds": total_time,
        "average_time_seconds": total_time / len(test_dataset),
        "normalized": {
            "exact_matches": exact_matches_norm,
            "exact_match_rate": exact_match_rate_norm,
            "precision_micro": normalized_scores["precision"],
            "recall_micro": normalized_scores["recall"],
            "f1_micro": normalized_scores["f1"],
            "true_positive": total_tp_norm,
            "false_positive": total_fp_norm,
            "false_negative": total_fn_norm,
        },
        "field_metrics_strict": format_field_metrics(field_metrics_strict),
        "field_metrics_normalized": format_field_metrics(field_metrics_normalized),
    }

    if device == "cuda":
        summary["gpu"] = torch.cuda.get_device_name(0)
        summary["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1024**3

    # Export CSV par document.
    csv_path = OUTPUT_DIR / "evaluation_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    # Export JSON détaillé et résumé.
    with open(OUTPUT_DIR / "evaluation_details.json", "w", encoding="utf-8") as file:
        json.dump(detailed_results, file, indent=4, ensure_ascii=False)
    with open(OUTPUT_DIR / "evaluation_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4, ensure_ascii=False)

    # Export CSV dédié aux métriques par champ.
    field_csv_path = OUTPUT_DIR / "evaluation_field_metrics.csv"
    field_rows = []
    for mode, metrics in (
        ("strict", summary["field_metrics_strict"]),
        ("normalized", summary["field_metrics_normalized"]),
    ):
        for field, values in metrics.items():
            field_rows.append({"mode": mode, "field": field, **values})
    with open(field_csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["mode", "field", "tp", "fp", "fn", "precision", "recall", "f1"],
        )
        writer.writeheader()
        writer.writerows(field_rows)

    print("\n========== ÉVALUATION STRICTE ==========")
    print(f"Exact Match : {exact_match_rate:.2%}")
    print(f"Precision   : {strict_scores['precision']:.2%}")
    print(f"Recall      : {strict_scores['recall']:.2%}")
    print(f"F1-score    : {strict_scores['f1']:.2%}")

    print("\n========== ÉVALUATION NORMALISÉE ==========")
    print(f"Exact Match : {exact_match_rate_norm:.2%}")
    print(f"Precision   : {normalized_scores['precision']:.2%}")
    print(f"Recall      : {normalized_scores['recall']:.2%}")
    print(f"F1-score    : {normalized_scores['f1']:.2%}")

    print("\n========== MÉTRIQUES PAR CHAMP (NORMALISÉES) ==========")
    print(f"{'Champ':<20} {'Précision':>12} {'Rappel':>12} {'F1':>12} {'TP':>8} {'FP':>8} {'FN':>8}")
    for field, values in summary["field_metrics_normalized"].items():
        print(
            f"{field:<20} {values['precision']:>11.2%} {values['recall']:>11.2%} "
            f"{values['f1']:>11.2%} {values['tp']:>8} {values['fp']:>8} {values['fn']:>8}"
        )

    print("\n========== PERFORMANCE ==========")
    print(f"Temps total   : {total_time:.2f} secondes")
    print(f"Temps moyen   : {total_time / len(test_dataset):.2f} secondes")
    if device == "cuda":
        print(f"VRAM maximale : {summary['peak_vram_gb']:.2f} GB")

    print("\nFichiers enregistrés dans :", OUTPUT_DIR)
    print("Métriques par champ :", field_csv_path)


if __name__ == "__main__":
    main()