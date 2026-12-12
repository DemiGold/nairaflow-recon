"""Value-level normalisation tests (etl/normalization.py). Expectations are hand-computed."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from etl.normalization import (
    business_date, looks_scientific, map_payment_method, map_provider, mask_account, normalize_reference,
    parse_amount, parse_temporal, resolve_date_order,
)

UTC = timezone.utc


# --------------------------------------------------------------------------- currency
@pytest.mark.parametrize(("raw", "kobo"), [
    ("15000", 1_500_000),
    ("15000.00", 1_500_000),
    ("15000.5", 1_500_050),
    ("15,000.00", 1_500_000),
    ("1,234,567.89", 123_456_789),
    ("₦15,000.00", 1_500_000),
    ("₦ 15,000", 1_500_000),
    ("NGN 15,000.00", 1_500_000),
    ("ngn15000", 1_500_000),
    ("N15,000", 1_500_000),
    ("#15,000", 1_500_000),          # '#' used for Naira when ₦ is unavailable
    ("15,000.00 NGN", 1_500_000),
    ("  44,775.00  ", 4_477_500),
    ("0.05", 5),
    ("0", 0),
])
def test_amount_positive_formats(raw: str, kobo: int) -> None:
    r = parse_amount(raw)
    assert (r.kobo, r.error, r.negative_sign, r.marker) == (kobo, None, False, None)


@pytest.mark.parametrize(("raw", "kobo", "negative_sign", "marker"), [
    ("(2,500.00)", -250_000, True, None),
    ("₦(2,500.00)", -250_000, True, None),
    ("(₦2,500.00)", -250_000, True, None),
    ("-2,500", -250_000, True, None),
    ("-₦2,500.00", -250_000, True, None),
    ("2,500.00-", -250_000, True, None),       # trailing minus used by some core-banking exports
    ("2,500.00 DR", -250_000, False, "DR"),
    ("2,500.00DR", -250_000, False, "DR"),
    ("2,500.00 Dr.", -250_000, False, "DR"),
    ("DR 2,500.00", -250_000, False, "DR"),
    ("(2,500.00) DR", -250_000, True, "DR"),   # consistent markers are fine
    ("2,500.00 CR", 250_000, False, "CR"),
    ("CR 2,500.00", 250_000, False, "CR"),
])
def test_amount_signs_and_drcr(raw: str, kobo: int, negative_sign: bool, marker: str | None) -> None:
    r = parse_amount(raw)
    assert (r.kobo, r.error, r.negative_sign, r.marker) == (kobo, None, negative_sign, marker)


@pytest.mark.parametrize(("raw", "code"), [
    ("15.000,00", "E_AMOUNT_FORMAT"),      # European: is it 15 or 15,000? refuse
    ("1,50,000", "E_AMOUNT_FORMAT"),       # wrong grouping
    ("15 000", "E_AMOUNT_FORMAT"),
    ("abc", "E_AMOUNT_FORMAT"),
    ("12.3.4", "E_AMOUNT_FORMAT"),
    (".50", "E_AMOUNT_FORMAT"),
    ("(-500)", "E_AMOUNT_FORMAT"),         # double negative
    ("CR", "E_AMOUNT_FORMAT"),
    ("1.5E+04", "E_AMOUNT_SCIENTIFIC"),
    ("15000.005", "E_AMOUNT_PRECISION"),
    ("15,000.123", "E_AMOUNT_PRECISION"),
    ("$500", "E_AMOUNT_CURRENCY"),
    ("USD 500", "E_AMOUNT_CURRENCY"),
    ("€500", "E_AMOUNT_CURRENCY"),
    ("-500 CR", "E_AMOUNT_SIGN_CONFLICT"),
    ("CR (500)", "E_AMOUNT_SIGN_CONFLICT"),
])
def test_amount_rejections(raw: str, code: str) -> None:
    r = parse_amount(raw)
    assert r.kobo is None and r.error == code


def test_amount_empty_is_missing_not_error() -> None:
    r = parse_amount("   ")
    assert r.is_empty and r.kobo is None and r.error is None


def test_excel_float_noise_rounded_only_for_numeric_cells() -> None:
    # 0.1 + 0.2 in binary floating point; Excel would show 0.3
    r = parse_amount("0.30000000000000004", cell_type="number")
    assert (r.kobo, r.warning) == (30, "W_EXCEL_FLOAT_ROUNDED")
    # The same text typed into a CSV is not float noise; it is a real 17-decimal value: refuse
    assert parse_amount("0.30000000000000004").error == "E_AMOUNT_PRECISION"
    # A real third decimal in an Excel cell is far above the tolerance: refuse
    assert parse_amount("15000.005", cell_type="number").error == "E_AMOUNT_PRECISION"


# --------------------------------------------------------------------------- date order
def test_date_order_configured_wins() -> None:
    d = resolve_date_order(["04/07/2026"], "DMY", field_name="value_date")
    assert (d.order, d.source, d.clarification) == ("DMY", "configured", None)


def test_date_order_inferred_day_first() -> None:
    d = resolve_date_order(["04/07/2026", "13/07/2026", "31/07/2026"], "auto", field_name="value_date")
    assert (d.order, d.source) == ("DMY", "inferred") and "2 of 3" in d.evidence


def test_date_order_inferred_month_first() -> None:
    d = resolve_date_order(["07/04/2026", "07/13/2026"], "auto", field_name="value_date")
    assert d.order == "MDY"


def test_date_order_ambiguous_asks() -> None:
    d = resolve_date_order(["04/07/2026", "05/07/2026", "12/11/2026"], "auto", field_name="value_date")
    assert d.order is None and d.clarification is not None
    assert d.clarification.code == "C_DATE_ORDER_AMBIGUOUS" and d.clarification.options == ("DMY", "MDY")


def test_date_order_conflict_asks() -> None:
    d = resolve_date_order(["13/07/2026", "07/13/2026"], "auto", field_name="value_date")
    assert d.clarification is not None and d.clarification.code == "C_DATE_ORDER_CONFLICT"


def test_iso_and_month_names_never_need_order() -> None:
    d = resolve_date_order(["2026-07-04", "04-Jul-2026", "Jul 4, 2026", ""], "auto", field_name="x")
    assert (d.order, d.source, d.clarification) == (None, "not_needed", None)


# --------------------------------------------------------------------------- timestamps & zones
def test_explicit_offset_wins_over_default() -> None:
    r = parse_temporal("2026-07-01T10:55:05+00:00", order=None, default_tz="Africa/Lagos", want="timestamp")
    assert r.utc == datetime(2026, 7, 1, 10, 55, 5, tzinfo=UTC)
    assert r.tz_source == "explicit:+00:00"


def test_naive_wat_converted_to_utc() -> None:
    # 09:20:28 in Lagos (UTC+1) is 08:20:28 UTC
    r = parse_temporal("2026-07-01 09:20:28", order=None, default_tz="Africa/Lagos", want="timestamp")
    assert r.utc == datetime(2026, 7, 1, 8, 20, 28, tzinfo=UTC) and r.tz_source == "assumed:Africa/Lagos"


def test_naive_utc_provider_converted() -> None:
    # HarmattanPay exports host time in UTC: 23:30 UTC on 1 July is 00:30 on 2 July in Lagos
    r = parse_temporal("2026-07-01 23:30:00", order=None, default_tz="UTC", want="timestamp")
    assert r.utc == datetime(2026, 7, 1, 23, 30, tzinfo=UTC) and r.tz_source == "assumed:UTC"
    assert business_date(r.utc, "Africa/Lagos") == date(2026, 7, 2)


@pytest.mark.parametrize(("raw", "order", "expected_utc"), [
    ("04/07/2026 14:05", "DMY", datetime(2026, 7, 4, 13, 5, tzinfo=UTC)),
    ("04/07/2026 14:05", "MDY", datetime(2026, 4, 7, 13, 5, tzinfo=UTC)),
    ("04-07-2026 2:05 PM", "DMY", datetime(2026, 7, 4, 13, 5, tzinfo=UTC)),
    ("04.07.2026 12:00 AM", "DMY", datetime(2026, 7, 3, 23, 0, tzinfo=UTC)),
    ("04-Jul-2026 14:05:09", None, datetime(2026, 7, 4, 13, 5, 9, tzinfo=UTC)),
    ("Jul 4, 2026 14:05", None, datetime(2026, 7, 4, 13, 5, tzinfo=UTC)),
    ("2026-07-04T14:05:09.250Z", None, datetime(2026, 7, 4, 14, 5, 9, 250000, tzinfo=UTC)),
    ("2026/07/04 14:05", None, datetime(2026, 7, 4, 13, 5, tzinfo=UTC)),
])
def test_timestamp_formats(raw: str, order: str | None, expected_utc: datetime) -> None:
    r = parse_temporal(raw, order=order, default_tz="Africa/Lagos", want="timestamp")
    assert r.error is None and r.utc == expected_utc


@pytest.mark.parametrize("raw", ["31/02/2026", "2026-13-01", "25:00", "hello", "2026-07-01 24:30", "13/07/2026 13:00 PM"])
def test_invalid_timestamps(raw: str) -> None:
    assert parse_temporal(raw, order="DMY", default_tz="Africa/Lagos", want="timestamp").error == "E_TS_FORMAT"


def test_numeric_date_without_decided_order_is_error() -> None:
    assert parse_temporal("04/07/2026", order=None, default_tz="UTC", want="timestamp").error == "E_TS_FORMAT"


def test_missing_timezone_configuration_is_error() -> None:
    r = parse_temporal("2026-07-01 09:00", order=None, default_tz=None, want="timestamp")
    assert r.error == "E_TS_TIMEZONE_UNKNOWN"


def test_date_only_and_two_digit_year_warnings() -> None:
    r = parse_temporal("04/07/26", order="DMY", default_tz="Africa/Lagos", want="timestamp")
    assert r.utc == datetime(2026, 7, 3, 23, 0, tzinfo=UTC)
    assert set(r.warnings) == {"W_TWO_DIGIT_YEAR", "W_TS_DATE_ONLY"}


def test_dates_are_calendar_dates_not_converted() -> None:
    r = parse_temporal("2026-07-01", order=None, default_tz=None, want="date")
    assert r.value_date == date(2026, 7, 1) and r.error is None
    assert parse_temporal("31/04/2026", order="DMY", default_tz=None, want="date").error == "E_DATE_FORMAT"


# --------------------------------------------------------------------------- references, enums, masking
def test_reference_normalisation_keeps_leading_zeros() -> None:
    assert normalize_reference(" 012345678901 ") == "012345678901"
    assert normalize_reference("ft-2607/01 abc") == "FT260701ABC"


def test_scientific_reference_detected() -> None:
    assert looks_scientific("1.23457E+11") and not looks_scientific("012345678901")


@pytest.mark.parametrize(("raw", "masked"), [
    ("0123456789", "******6789"), ("******4821", "******4821"), ("012-345-6789", "******6789"), ("12", "******"),
])
def test_mask_account(raw: str, masked: str) -> None:
    assert mask_account(raw) == masked


def test_payment_method_aliases() -> None:
    aliases = {"pos": "POS", "card": "POS", "trf": "Transfer", "bank transfer": "Transfer"}
    canon = ("POS", "Transfer", "Cash")
    assert map_payment_method(" Bank  Transfer ", aliases, canon) == "Transfer"
    assert map_payment_method("CASH", aliases, canon) == "Cash"
    assert map_payment_method("crypto", aliases, canon) is None


def test_provider_mapping() -> None:
    codes = ("LAGOONPAY", "SAVANNAPOS")
    assert map_provider("Lagoon Pay", codes) == "LAGOONPAY"
    assert map_provider("savanna-pos", codes) == "SAVANNAPOS"
    assert map_provider("OtherPay", codes) is None
