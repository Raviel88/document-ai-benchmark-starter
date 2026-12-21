"""Rule-based parser: OCR text lines -> CORD-like JSON."""
from __future__ import annotations

import re

# 46,000 | 46.000 | 1.250.000 | 500 | Rp46.000 | @23,000 | -5,000 | (5.000)
AMOUNT = re.compile(r"^@?(?:rp\.?)?[-(]?(?:\d{1,3}(?:[.,]\d{3})+|\d{3,7}|0)\)?$", re.I)
QTY = re.compile(r"^(?:(\d{1,2})[x×]|[x×](\d{1,2})|(\d{1,2}))$", re.I)
NOISE = {"x", "×", "@", "rp", "rp.", ":", "=", "|"}

# Order matters: the first match wins ("subtotal" must be tested before "total").
SUMMARY = [
    ("sub_total", "subtotal_price", r"\b(?:sub[\s-]*t[a-z]*|su[\s-]*otal|cubta?tal)"),
    ("total", "menuqty_cnt", r"(?:total\s*(?:item|qty)|item\s*count)"),
    ("sub_total", "service_price", r"\b(?:service|svc|serv|(?:suc|svc|ovc) chg)\b"),
    ("sub_total", "tax_price", r"\b(?:tax|pajak|ppn|pb\s?[1i]|p\.\s?rest|vat)\b"),
    ("sub_total", "discount_price", r"\b(?:disc(?:ount)?|diskon)\b"),
    ("total", "changeprice", r"\b(?:change|kembali(?:an)?\b|kemba\s*[l|i])"),
    ("total", "cashprice", r"\b(?:cash|tunai|tendered|bayar)\b"),
    ("total", "creditcardprice", r"\b(?:debit|credit|card|bca|visa|master)\b"),
    ("total", "total_price", r"\b(?:grand\s*)?t[o0]ta[l1]\b"),
]


def _tokens(line: str) -> list[str]:
    """Split a line, dropping OCR punctuation around tokens ("*7,000", "20,000.")."""
    cleaned = (t.strip("*~.,:;'\"‘’“”|[]{}_=!") for t in line.split())
    return [t for t in cleaned if t]


def _split(line: str) -> dict:
    """Peel quantity and prices off the right of a line, then read a leading quantity."""
    tokens = [t for t in _tokens(line) if t.lower() not in NOISE]
    amounts: list[str] = []
    qty = None
    while tokens:
        token = tokens[-1]
        if AMOUNT.match(token):
            amounts.insert(0, token)
        elif qty is None and QTY.match(token):
            qty = token
        else:
            break
        tokens.pop()
    if qty is None and tokens and QTY.match(tokens[0]):
        qty = tokens.pop(0)
    return {"name": " ".join(tokens).strip(" :-"), "qty": qty, "amounts": amounts}


def _item(name: str, qty: str | None, amounts: list[str]) -> dict:
    item: dict = {"nm": name}
    if qty:
        item["cnt"] = qty
    if amounts:
        item["price"] = amounts[-1]
    if len(amounts) > 1:
        item["unitprice"] = amounts[-2]
    return item


def parse_lines(lines: list[str]) -> dict:
    menu: list[dict] = []
    result: dict = {"menu": menu, "sub_total": {}, "total": {}}
    pending = ""  # item name waiting for its price on the next line
    in_summary = False
    waiting = None  # billing label whose amount is on the next line

    for raw in lines:
        line = " ".join(raw.split())
        # OCR often splits thousands: "46, 000" or "57 .200"
        line = re.sub(r"(?<=\d)(?: ?([.,]) | ([.,]))(?=\d{3}\b)", lambda m: m[1] or m[2], line)
        if not line:
            continue

        match = next(((s, f) for s, f, p in SUMMARY if re.search(p, line, re.I)), None)
        if match:
            section, field = match
            numbers = [t for t in _tokens(line) if AMOUNT.match(t) or QTY.match(t)]
            waiting = None if numbers else match
            if numbers:
                # A discount printed between items belongs to the previous item.
                if field == "discount_price" and menu and not in_summary:
                    menu[-1]["discountprice"] = numbers[-1]
                else:
                    result[section][field] = numbers[-1]
                    in_summary = True
            if not numbers:
                in_summary = in_summary or field in ("subtotal_price", "total_price")
            pending = ""
            continue
        if waiting:
            tokens = [t for t in _tokens(line) if t.lower() not in NOISE]
            if len(tokens) == 1 and AMOUNT.match(tokens[0]):
                result[waiting[0]][waiting[1]] = tokens[0]
                waiting = None
                continue
            waiting = None
        if in_summary:
            continue  # footer: no more items

        is_sub = line[0] in "+*>-"
        parts = _split(line.lstrip("+*>- ") if is_sub else line)
        name, qty, amounts = parts["name"], parts["qty"], parts["amounts"]
        has_letters = bool(re.search(r"[A-Za-z]{2}", name))

        if line.startswith("-") and not has_letters and amounts and menu:
            menu[-1]["discountprice"] = "-" + amounts[-1].lstrip("-")
        elif is_sub and has_letters and menu:
            menu[-1].setdefault("sub", []).append(_item(name, qty, amounts))
        elif has_letters and amounts:
            menu.append(_item(name, qty, amounts))
            pending = ""
        elif has_letters:
            pending = name  # also catches headers; overwritten by the next name
        elif amounts and pending:
            menu.append(_item(pending, qty, amounts))
            pending = ""

    return result


def group_rows(words: list[tuple[float, float, float, str]]) -> list[str]:
    """Rebuild visual lines from (y_center, height, x_left, text) words.

    Grouping on height on the page keeps a name and its price together even when
    the OCR puts them in different blocks. It assumes the ticket is roughly straight.
    """
    rows: list[list] = []
    for word in sorted(words):
        if rows and abs(word[0] - rows[-1][-1][0]) < 0.6 * word[1]:
            rows[-1].append(word)
        else:
            rows.append([word])
    return [" ".join(w[3] for w in sorted(row, key=lambda w: w[2])) for row in rows]