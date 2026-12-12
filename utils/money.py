"""Exact monetary arithmetic for NairaFlow Recon.

All authoritative amounts are held as **integer kobo** (1 NGN = 100 kobo).
Binary floating point is never used for financial totals: ``0.1 + 0.2`` is
not exactly ``0.3`` in IEEE-754, and such errors accumulate over thousands of
transactions. Integers are exact, and ``decimal.Decimal`` is used wherever a
fractional rate (for example a 0.5% fee) must be applied.

See docs/12_MATHEMATICAL_FOUNDATIONS.md section 1 for the rationale.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

KOBO_PER_NAIRA = 100

# Canonical machine format: optional minus, digits, optional 1-2 decimals.
# Messy human formats ("₦15,000.00", "15,000") are handled by the ETL layer
# (Phase 2), which converts them to this canonical form first.
_CANONICAL_AMOUNT = re.compile(r"^-?\d+(\.\d{1,2})?$")


class MoneyError(ValueError):
    """Raised when a value cannot be represented exactly as NGN kobo."""


def naira_to_kobo(value: str | Decimal | int) -> int:
    """Convert a canonical Naira amount to integer kobo, exactly.

    Args:
        value: A canonical decimal string such as ``"15000.00"``, a
            ``Decimal``, or an ``int`` number of whole Naira.

    Returns:
        The amount in kobo.

    Raises:
        MoneyError: If the value is a float, is malformed, or has more than
            two decimal places (sub-kobo precision would be silently lost).
    """
    if isinstance(value, bool) or isinstance(value, float):
        raise MoneyError("Floats are not accepted for money; pass a string or Decimal.")
    if isinstance(value, int):
        return value * KOBO_PER_NAIRA
    if isinstance(value, str):
        text = value.strip()
        if not _CANONICAL_AMOUNT.match(text):
            raise MoneyError(f"Not a canonical NGN amount: {value!r}")
        dec = Decimal(text)
    elif isinstance(value, Decimal):
        dec = value
    else:
        raise MoneyError(f"Unsupported money type: {type(value).__name__}")

    try:
        kobo = dec * KOBO_PER_NAIRA
    except InvalidOperation as exc:  # pragma: no cover - defensive
        raise MoneyError(f"Invalid amount: {value!r}") from exc
    if kobo != kobo.to_integral_value():
        raise MoneyError(f"Amount has sub-kobo precision: {value!r}")
    return int(kobo)


def kobo_to_naira_str(kobo: int) -> str:
    """Format integer kobo as a canonical two-decimal Naira string.

    >>> kobo_to_naira_str(1500075)
    '15000.75'
    >>> kobo_to_naira_str(-5)
    '-0.05'
    """
    if not isinstance(kobo, int) or isinstance(kobo, bool):
        raise MoneyError("kobo must be an int")
    sign = "-" if kobo < 0 else ""
    whole, frac = divmod(abs(kobo), KOBO_PER_NAIRA)
    return f"{sign}{whole}.{frac:02d}"


def apply_percent_half_up(amount_kobo: int, rate_percent: Decimal) -> int:
    """Return ``amount_kobo * rate_percent / 100`` rounded half-up to a kobo.

    Half-up ("commercial") rounding: 500.5 kobo -> 501 kobo. The rounding
    rule is a business convention; it is centralised here so it can be
    changed in one place if a provider documents a different convention.
    """
    if not isinstance(rate_percent, Decimal):
        raise MoneyError("rate_percent must be a Decimal")
    raw = Decimal(amount_kobo) * rate_percent / Decimal(100)
    return int(raw.quantize(Decimal(1), rounding=ROUND_HALF_UP))


@dataclass(frozen=True)
class FeeSchedule:
    """A percentage fee with optional minimum and cap, all in kobo.

    fee(g) = min( cap, max( min_fee, round_half_up(g * r / 100) ) ),
    and never more than the gross amount g itself.

    This describes ONE merchant's contracted terms with ONE provider. There is
    no universal provider fee; schedules always come from configuration.
    """

    rate_percent: Decimal
    min_fee_kobo: int = 0
    cap_kobo: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.rate_percent, Decimal):
            raise MoneyError("rate_percent must be a Decimal")
        if self.rate_percent < 0:
            raise MoneyError("rate_percent must be non-negative")
        if self.min_fee_kobo < 0:
            raise MoneyError("min_fee_kobo must be non-negative")
        if self.cap_kobo is not None and self.cap_kobo < self.min_fee_kobo:
            raise MoneyError("cap_kobo must be >= min_fee_kobo")

    def fee_for(self, gross_kobo: int) -> int:
        """Expected fee in kobo for a transaction of ``gross_kobo``."""
        if gross_kobo < 0:
            raise MoneyError("gross_kobo must be non-negative")
        fee = apply_percent_half_up(gross_kobo, self.rate_percent)
        fee = max(fee, self.min_fee_kobo)
        if self.cap_kobo is not None:
            fee = min(fee, self.cap_kobo)
        return min(fee, gross_kobo)

    def net_for(self, gross_kobo: int) -> int:
        """Expected net settlement (gross minus expected fee) in kobo."""
        return gross_kobo - self.fee_for(gross_kobo)
