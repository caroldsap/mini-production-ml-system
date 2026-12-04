import pytest
from pydantic import ValidationError

from src.serving.schemas import TransactionRequest

OK = {"transaction_id": "a", "step": 1, "type": "payment", "amount": 10.0}


def test_valid_minimal_and_type_normalised():
    t = TransactionRequest(**OK)
    assert t.type == "PAYMENT" and t.oldbalance_org is None


@pytest.mark.parametrize("patch", [
    {"amount": -1}, {"amount": float("nan")}, {"amount": float("inf")}, {"amount": "abc"},
    {"step": 0}, {"transaction_id": ""}, {"type": ""}, {"extra": 1}, {"oldbalance_org": -5},
    {"amount": 1e14},
])
def test_invalid_payloads_rejected(patch):
    with pytest.raises(ValidationError):
        TransactionRequest(**{**OK, **patch})


def test_missing_required_field_rejected():
    bad = {k: v for k, v in OK.items() if k != "amount"}
    with pytest.raises(ValidationError):
        TransactionRequest(**bad)
