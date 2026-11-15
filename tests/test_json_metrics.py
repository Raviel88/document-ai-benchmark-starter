from src.evaluation.json_metrics import document_exact_match, flatten_leaf_fields, micro_field_prf


def test_document_exact_match_ignores_dict_key_order_and_whitespace():
    assert document_exact_match({"a": " x  y ", "b": 1}, {"b": 1, "a": "x y"}) == 1.0


def test_flatten_leaf_fields():
    assert flatten_leaf_fields({"total": {"value": "12.00"}}) == {"total.value": "12.00"}


def test_micro_field_prf():
    result = micro_field_prf([{"a": "1", "b": "2"}], [{"a": "1", "b": "3"}])
    assert result == {"precision": 0.5, "recall": 0.5, "f1": 0.5}
