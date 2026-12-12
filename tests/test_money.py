"""Unit tests for exact money arithmetic (utils/money.py).

Expected values are worked out by hand, NOT by calling the code under test,
so a bug in the implementation cannot hide inside the expectation.
"""

from decimal import Decimal

import pytest

from utils.money import FeeSchedule, MoneyError, apply_percent_half_up, kobo_to_naira_str, naira_to_kobo


@pytest.mark.parametrize(
    ("text", "kobo"),
    [("15000.00", 1_500_000), ("15000", 1_500_000), ("0.05", 5), ("1.5", 150), ("-250.75", -25_075), ("0", 0)],
)
def test_naira_to_kobo_canonical(text: str, kobo: int) -> None:
    assert naira_to_kobo(text) == kobo


def test_naira_to_kobo_int_and_decimal() -> None:
    assert naira_to_kobo(45_000) == 4_500_000
    assert naira_to_kobo(Decimal("44775.00")) == 4_477_500


@pytest.mark.parametrize("bad", ["1.005", "₦15,000.00", "15,000", "abc", "", "1e3", " 12.3.4"])
def test_naira_to_kobo_rejects_non_canonical(bad: str) -> None:
    with pytest.raises(MoneyError):
        naira_to_kobo(bad)


def test_naira_to_kobo_rejects_float() -> None:
    with pytest.raises(MoneyError):
        naira_to_kobo(0.1)  # type: ignore[arg-type]


def test_float_trap_is_why_we_use_kobo() -> None:
    # The motivating example: binary floats cannot represent 0.1 exactly.
    assert 0.1 + 0.2 != 0.3
    assert naira_to_kobo("0.10") + naira_to_kobo("0.20") == naira_to_kobo("0.30")


@pytest.mark.parametrize(("kobo", "text"), [(1_500_075, "15000.75"), (5, "0.05"), (-5, "-0.05"), (0, "0.00")])
def test_kobo_to_naira_str(kobo: int, text: str) -> None:
    assert kobo_to_naira_str(kobo) == text


def test_round_trip() -> None:
    for kobo in (0, 1, 99, 100, 123_456_789, -42):
        assert naira_to_kobo(kobo_to_naira_str(kobo)) == kobo


def test_half_up_rounding() -> None:
    # 0.5% of NGN 1,001.00 = 100,100 kobo * 0.005 = 500.5 kobo -> 501 (half-up)
    assert apply_percent_half_up(100_100, Decimal("0.5")) == 501
    # 0.5% of NGN 1,000.99 = 500.495 kobo -> 500
    assert apply_percent_half_up(100_099, Decimal("0.5")) == 500


class TestFeeSchedule:
    lagoon = FeeSchedule(Decimal("0.50"), min_fee_kobo=0, cap_kobo=10_000)       # 0.5%, cap NGN 100
    harmattan = FeeSchedule(Decimal("0.45"), min_fee_kobo=2_000, cap_kobo=20_000)  # 0.45%, min 20, cap 200

    def test_plain_percentage(self) -> None:
        # NGN 15,000 * 0.5% = NGN 75.00
        assert self.lagoon.fee_for(1_500_000) == 7_500

    def test_cap_applies(self) -> None:
        # NGN 50,000 * 0.5% = NGN 250 -> capped at NGN 100
        assert self.lagoon.fee_for(5_000_000) == 10_000

    def test_minimum_applies(self) -> None:
        # NGN 2,000 * 0.45% = NGN 9 -> raised to minimum NGN 20
        assert self.harmattan.fee_for(200_000) == 2_000

    def test_fee_never_exceeds_gross(self) -> None:
        # NGN 10 sale with NGN 20 minimum fee -> fee limited to NGN 10
        assert self.harmattan.fee_for(1_000) == 1_000

    def test_worked_batch_example(self) -> None:
        # docs/12 worked example: 10,000 + 15,000 + 20,000 at 0.5% capped 100
        fees = [self.lagoon.fee_for(g) for g in (1_000_000, 1_500_000, 2_000_000)]
        assert fees == [5_000, 7_500, 10_000]                      # NGN 50, 75, 100
        assert sum(self.lagoon.net_for(g) for g in (1_000_000, 1_500_000, 2_000_000)) == 4_477_500  # NGN 44,775

    def test_rejects_float_rate(self) -> None:
        with pytest.raises(MoneyError):
            FeeSchedule(0.5)  # type: ignore[arg-type]

    def test_rejects_cap_below_minimum(self) -> None:
        with pytest.raises(MoneyError):
            FeeSchedule(Decimal("1"), min_fee_kobo=500, cap_kobo=100)
