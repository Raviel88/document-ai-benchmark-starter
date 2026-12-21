"""Align predicted items to reference items before scoring CORD parses."""
from __future__ import annotations

import re
from difflib import SequenceMatcher


def _as_list(value) -> list:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _clean(value, key: str = ""):
    """Compare prices and counts on digits (and sign) only; names ignore case."""
    if isinstance(value, dict):
        return {k: ([_clean(x) for x in _as_list(v)] if k in ("menu", "sub") else _clean(v, k))
                for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v, key) for v in value]
    text = str(value).strip().lower()
    if "price" in key or "cnt" in key:
        sign = "-" if text.lstrip("rp. ").startswith(("-", "(")) else ""
        return sign + re.sub(r"\D", "", text)
    return text


def _name(item: dict) -> str:
    return " ".join(str(x) for x in _as_list(item.get("nm")))


def align(prediction: dict, reference: dict) -> tuple[dict, dict]:
    """Reorder predicted menu items so one missed item does not shift all the others."""
    pred, ref = _clean(prediction), _clean(reference)
    p_items, r_items = pred.get("menu", []), ref.get("menu", [])
    pairs = sorted(
        ((SequenceMatcher(None, _name(p), _name(r)).ratio(), i, j)
         for i, p in enumerate(p_items) for j, r in enumerate(r_items)),
        reverse=True,
    )
    slots: list = [{} for _ in r_items]  # {} = missed item, contributes no field
    used_p, used_r = set(), set()
    for score, i, j in pairs:
        if score >= 0.5 and i not in used_p and j not in used_r:
            slots[j] = p_items[i]
            used_p.add(i)
            used_r.add(j)
    pred["menu"] = slots + [p for i, p in enumerate(p_items) if i not in used_p]
    return pred, ref
