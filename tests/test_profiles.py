"""Column-mapping profiles (etl/profiles.py)."""

from __future__ import annotations

import pytest

from etl.profiles import PROFILE_DIR, MappingProfile, detect_header, load_profile, normalize_header, resolve_columns
from utils.config import ConfigError


@pytest.mark.parametrize(("raw", "norm"), [
    ("Txn. Amount (₦)", "txn amount"), ("VALUE_DATE", "value date"), ("  Credit (NGN) ", "credit"),
    ("Amount in Naira", "amount in"), ("DR/CR", "dr cr"),
])
def test_normalize_header(raw: str, norm: str) -> None:
    assert normalize_header(raw) == norm


@pytest.mark.parametrize("path", sorted(PROFILE_DIR.glob("*.toml")), ids=lambda p: p.stem)
def test_shipped_profiles_load(path) -> None:
    p = load_profile(path)
    assert p.name == path.stem


def _bank(**kw) -> MappingProfile:
    base = dict(name="t", source_type="bank", columns={
        "bank_ref": ("ref",), "value_date": ("value date",), "narration": ("narration",),
        "credit_amount_ngn": ("credit",), "debit_amount_ngn": ("debit",), "bank_name": ("bank",),
        "account_identifier": ("account",)})
    base.update(kw)
    return MappingProfile(**base)


def test_alias_used_for_two_fields_is_a_config_error() -> None:
    with pytest.raises(ConfigError):
        _bank(columns={"credit_amount_ngn": ("amount",), "debit_amount_ngn": ("Amount",)})


def test_unknown_canonical_field_is_a_config_error() -> None:
    with pytest.raises(ConfigError):
        _bank(columns={"colour": ("x",)})


def test_header_detection_skips_preamble() -> None:
    rows = [["ATLANTIC DEMO BANK"], ["Account: ******4821", "Period: Jul 2026"], [],
            ["Ref", "Value Date", "Narration", "Credit", "Debit", "Balance"], ["x", "01/07/2026", "y", "1", "", "2"]]
    assert detect_header(rows, _bank()).header_index == 3


def test_header_not_found_asks() -> None:
    d = detect_header([["foo", "bar"], ["1", "2"]], _bank())
    assert d.header_index is None and d.clarification is not None and d.clarification.code == "C_HEADER_NOT_FOUND"


def test_missing_required_columns_reported_by_name() -> None:
    res = resolve_columns(["Ref", "Value Date", "Narration", "Credit"], _bank())
    c = [c for c in res.clarifications if c.code == "C_MISSING_COLUMNS"][0]
    assert c.evidence["missing"] == ["bank_name", "account_identifier"]


def test_constants_supply_missing_fields() -> None:
    res = resolve_columns(["Ref", "Value Date", "Narration", "Credit"],
                          _bank(constants={"bank_name": "X BANK", "account_identifier": "0123456789"}))
    assert res.clarifications == [] and set(res.constants) == {"bank_name", "account_identifier"}


def test_two_columns_for_one_field_asks() -> None:
    res = resolve_columns(["Ref", "Value Date", "Narration", "Credit", "credit", "Bank", "Account"], _bank())
    assert [c.code for c in res.clarifications] == ["C_DUPLICATE_COLUMN_MAPPING"]


def test_user_override_maps_unrecognised_header() -> None:
    header = ["Ref", "Posting Dt", "Narration", "Credit", "Bank", "Account"]
    assert resolve_columns(header, _bank()).clarifications  # 'Posting Dt' unknown
    res = resolve_columns(header, _bank(), overrides={"value_date": "Posting Dt"})
    assert res.clarifications == [] and res.field_to_index["value_date"] == 1


def test_unmapped_columns_listed() -> None:
    res = resolve_columns(["Ref", "Value Date", "Narration", "Credit", "Bank", "Account", "Branch Code"], _bank())
    assert res.unmapped_headers == ["Branch Code"]


def test_pos_needs_rrn_or_transaction_id() -> None:
    p = MappingProfile(name="p", source_type="pos", columns={
        "terminal_id": ("tid",), "transaction_time": ("time",), "gross_amount_ngn": ("amount",),
        "status": ("status",), "payment_provider": ("provider",), "rrn": ("rrn",)})
    missing = resolve_columns(["tid", "time", "amount", "status", "provider"], p).clarifications[0]
    assert missing.evidence["missing"] == ["rrn or transaction_id"]
