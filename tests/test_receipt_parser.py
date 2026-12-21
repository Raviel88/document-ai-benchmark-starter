import sys
from pathlib import Path

# Ajouter la racine du projet au chemin Python
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.item_alignment import align
from src.receipt_parser import parse_lines


def test_items_quantities_prices():
    out = parse_lines(["2 Nasi Goreng 50,000", "Es Teh 2 x 5.000 10.000", "Ayam Bakar", "1 @30.000 30.000"])
    assert [i["nm"] for i in out["menu"]] == ["Nasi Goreng", "Es Teh", "Ayam Bakar"]
    assert out["menu"][1] == {"nm": "Es Teh", "cnt": "2", "unitprice": "5.000", "price": "10.000"}
    assert out["menu"][2]["price"] == "30.000"


def test_sub_items_discount_and_totals():
    out = parse_lines(["1 Kopi Susu 20,000", "+ Extra Shot 5,000", "Disc -2,000",
                       "SUBTOTAL 23,000", "PB1 2,300", "TOTAL 25,300", "CASH 30,000", "Thank you 123"])
    assert len(out["menu"]) == 1
    assert out["menu"][0]["sub"][0]["nm"] == "Extra Shot"
    assert out["menu"][0]["discountprice"] == "-2,000"
    assert out["sub_total"] == {"subtotal_price": "23,000", "tax_price": "2,300"}
    assert out["total"] == {"total_price": "25,300", "cashprice": "30,000"}


def test_alignment_survives_a_missed_item():
    ref = {"menu": [{"nm": "Kopi", "price": "10,000"}, {"nm": "Roti", "price": "8,000"}]}
    pred, clean_ref = align({"menu": [{"nm": "Roti", "price": "8.000"}]}, ref)
    assert pred["menu"][1] == clean_ref["menu"][1]


def test_ocr_variants_seen_on_validation():
    out = parse_lines(["2 ORIGINAL BREWED TEA 46, 000", "SUBTTL 243, 000", "PBI 10% 25, 758",
                       "TOTAL 283, 338", "VISA 283, 338"])
    assert out["menu"] == [{"nm": "ORIGINAL BREWED TEA", "cnt": "2", "price": "46,000"}]
    assert out["sub_total"] == {"subtotal_price": "243,000", "tax_price": "25,758"}
    assert out["total"] == {"total_price": "283,338", "creditcardprice": "283,338"}
