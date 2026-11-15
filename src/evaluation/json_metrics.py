"""Small schema-agnostic JSON metrics for early experiments."""
from __future__ import annotations

from collections import Counter
from typing import Any


def _normalise(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _normalise(v) for k, v in sorted(value.items())}
    if isinstance(value, list):
        return [_normalise(v) for v in value]
    if isinstance(value, str):
        return " ".join(value.strip().split())
    return value


def document_exact_match(prediction: Any, reference: Any) -> float:
    """1.0 only when the normalised structures are identical; otherwise 0.0."""
    return float(_normalise(prediction) == _normalise(reference))


def flatten_leaf_fields(value: Any, prefix: str = "") -> dict[str, str]:
    """Flatten nested JSON to leaf paths; list indices are retained as path components."""
    result: dict[str, str] = {}
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            result.update(flatten_leaf_fields(child, path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            path = f"{prefix}[{index}]"
            result.update(flatten_leaf_fields(child, path))
    else:
        result[prefix] = str(_normalise(value))
    return result


def micro_field_prf(predictions: list[Any], references: list[Any]) -> dict[str, float]:
    """Exact-value micro precision/recall/F1 over flattened JSON leaf paths.

    A field is correct only if its path and normalised value match. This initial
    metric is intentionally strict; add task-specific matching for numeric fields
    and unordered receipt items once the output schema is fixed.
    """
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length")

    tp = fp = fn = 0
    for pred, ref in zip(predictions, references):
        pred_fields = flatten_leaf_fields(pred)
        ref_fields = flatten_leaf_fields(ref)
        pred_pairs = Counter(pred_fields.items())
        ref_pairs = Counter(ref_fields.items())
        tp += sum((pred_pairs & ref_pairs).values())
        fp += sum((pred_pairs - ref_pairs).values())
        fn += sum((ref_pairs - pred_pairs).values())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}
