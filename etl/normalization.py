"""Value-level normalisation: currency, dates/times, references, enums, masking.

Every function here is *pure*: same input, same output, no I/O. That makes
each rule testable with a table of examples (tests/test_normalization.py).

Design rule: normalisation must be injective on meaning. Two different
amounts, instants or identifiers must never collapse into one value. When a
value could mean two different things, we refuse (error / clarification)
rather than guess. See docs/04 §4 and docs/12 §1.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from etl.issues import Clarification
from utils.money import naira_to_kobo

# =========================================================================== #
# Currency
# =========================================================================== #
_THOUSANDS = re.compile(r"^\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?$")
_PLAIN = re.compile(r"^\d+(?:\.\d{1,2})?$")
_TOO_PRECISE = re.compile(r"^\d{1,3}(?:,\d{3})*\.\d{3,}$|^\d+\.\d{3,}$")
_SCIENTIFIC = re.compile(r"^\d+(?:\.\d+)?[eE][+-]?\d+$")
_EUROPEAN = re.compile(r"^\d{1,3}(?:\.\d{3})+(?:,\d{1,2})?$|^\d+,\d{1,2}$")
_DRCR_SUFFIX = re.compile(r"(?:^|(?<=[\d\s)]))\s*(DR|CR)\.?$", re.IGNORECASE)
_DRCR_PREFIX = re.compile(r"^(DR|CR)\.?\s+", re.IGNORECASE)
# '#' is widely used for Naira where the ₦ glyph is unavailable.
_NGN_MARKER = re.compile(r"^(?:₦|NGN|#|N(?=[\d(]))\s*|\s*(?:NGN)$", re.IGNORECASE)
_FOREIGN = re.compile(r"[$£€]|\b(?:USD|GBP|EUR)\b", re.IGNORECASE)
# Excel numeric cells within this distance of a 2-dp value are float noise.
_EXCEL_FLOAT_TOLERANCE = Decimal("0.000001")


@dataclass(frozen=True)
class AmountResult:
    """Outcome of parsing one amount cell.

    kobo:      signed integer kobo (negative if a minus, parentheses or DR marker
               is present) or None when empty / unparseable.
    negative_sign: True if a minus sign or parentheses were present.
    marker:    'DR', 'CR' or None, an explicit debit/credit indicator in the cell.
    error:     an E_* code when the cell cannot be trusted, else None.
    warning:   a W_* code for an accepted-but-adjusted value, else None.
    """

    kobo: int | None
    negative_sign: bool = False
    marker: str | None = None
    error: str | None = None
    warning: str | None = None
    message: str = ""

    @property
    def is_empty(self) -> bool:
        return self.kobo is None and self.error is None


def parse_amount(raw: str, *, cell_type: str = "text") -> AmountResult:
    """Parse a Nigerian-format NGN amount into signed integer kobo.

    Accepted examples (all -> 1,500,000 kobo unless noted):
        "15000", "15000.00", "15,000.00", "₦15,000.00", "NGN 15,000", "N15,000",
        "#15,000", "15,000.00 NGN"; "(2,500.00)" -> -250,000; "-2,500" -> -250,000;
        "2,500.00-" -> -250,000; "2,500.00 DR" -> -250,000 (marker DR);
        "2,500.00 CR" -> +250,000 (marker CR).

    Rejected (error code, never guessed): "15.000,00" (European), "1.5E+04",
    "15000.005", "$500", "1,50,000", "(-500)", "CR (500)".

    Args:
        raw: Cell text exactly as extracted.
        cell_type: "number" for Excel numeric cells (enables float-noise rounding).
    """
    text = (raw or "").strip()
    if text == "":
        return AmountResult(None)

    marker: str | None = None
    m = _DRCR_SUFFIX.search(text)
    if m:
        marker = m.group(1).upper()
        text = text[: m.start()].strip()
    else:
        m = _DRCR_PREFIX.match(text)
        if m:
            marker = m.group(1).upper()
            text = text[m.end():].strip()

    if _FOREIGN.search(text):
        return AmountResult(None, error="E_AMOUNT_CURRENCY", message="Non-NGN currency marker")

    text = _NGN_MARKER.sub("", text).strip()  # "₦(2,500.00)" form
    paren = text.startswith("(") and text.endswith(")")
    if paren:
        text = text[1:-1].strip()
    text = _NGN_MARKER.sub("", text).strip()  # "(₦2,500.00)" form

    minus = False
    if text.startswith("-"):
        minus, text = True, text[1:].strip()
    elif text.endswith("-"):
        minus, text = True, text[:-1].strip()
    text = _NGN_MARKER.sub("", text).strip()  # "-₦500" form

    if paren and minus:
        return AmountResult(None, error="E_AMOUNT_FORMAT", message="Both parentheses and a minus sign")
    negative_sign = paren or minus
    if marker == "CR" and negative_sign:
        return AmountResult(None, error="E_AMOUNT_SIGN_CONFLICT", message="CR marker with a negative sign")

    warning = None
    if _SCIENTIFIC.match(text):
        return AmountResult(None, error="E_AMOUNT_SCIENTIFIC", message="Scientific notation")
    if _THOUSANDS.match(text) or _PLAIN.match(text):
        digits = text.replace(",", "")
    elif _TOO_PRECISE.match(text):
        digits = text.replace(",", "")
        rounded = _round_excel_noise(digits) if cell_type == "number" else None
        if rounded is None:
            return AmountResult(None, error="E_AMOUNT_PRECISION", message="More than two decimal places")
        digits, warning = rounded, "W_EXCEL_FLOAT_ROUNDED"
    elif _EUROPEAN.match(text):
        return AmountResult(None, error="E_AMOUNT_FORMAT",
                            message="Looks like a European format (dot thousands / comma decimals)")
    else:
        return AmountResult(None, error="E_AMOUNT_FORMAT", message="Unrecognised amount format")

    magnitude = naira_to_kobo(digits)
    signed = -magnitude if (negative_sign or marker == "DR") else magnitude
    return AmountResult(signed, negative_sign=negative_sign, marker=marker, warning=warning)


def _round_excel_noise(digits: str) -> str | None:
    """Return the 2-dp value if ``digits`` is within float noise of it, else None.

    Example: Excel stores 0.1 + 0.2 as 0.30000000000000004 (binary double).
    The intended amount is 0.30, and the gap (4e-17) is far below 1e-6.
    """
    try:
        value = Decimal(digits)
    except InvalidOperation:  # pragma: no cover - regex already validated
        return None
    q = value.quantize(Decimal("0.01"))
    return str(q) if abs(value - q) < _EXCEL_FLOAT_TOLERANCE else None


# =========================================================================== #
# Dates and times
# =========================================================================== #
_MONTHS = {name: i for i, name in enumerate(
    ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), start=1)}
_FULL_MONTHS = {"january", "february", "march", "april", "may", "june", "july", "august", "september",
                "october", "november", "december", "sept"}
_TIME = (r"(?:[T\s]+(?P<H>\d{1,2}):(?P<M>\d{2})(?::(?P<S>\d{2})(?:\.(?P<f>\d{1,6}))?)?"
         r"\s*(?P<ampm>[AaPp]\.?[Mm]\.?)?)?\s*(?P<tz>Z|UTC|GMT|[+-]\d{2}:?\d{2})?")
_ISO = re.compile(r"^(?P<y>\d{4})[-/.](?P<m>\d{1,2})[-/.](?P<d>\d{1,2})" + _TIME + r"$", re.IGNORECASE)
_NUMERIC = re.compile(r"^(?P<a>\d{1,2})[-/.](?P<b>\d{1,2})[-/.](?P<y>\d{4}|\d{2})" + _TIME + r"$", re.IGNORECASE)
_TEXT_DMY = re.compile(r"^(?P<d>\d{1,2})[-\s](?P<mon>[A-Za-z]{3,9})[-\s,]+(?P<y>\d{4}|\d{2})" + _TIME + r"$",
                       re.IGNORECASE)
_TEXT_MDY = re.compile(r"^(?P<mon>[A-Za-z]{3,9})\s+(?P<d>\d{1,2}),?\s+(?P<y>\d{4})" + _TIME + r"$", re.IGNORECASE)

DATE_ORDERS = ("auto", "DMY", "MDY")


@dataclass(frozen=True)
class DateOrderDecision:
    """How day/month order was decided for one column (recorded for audit)."""

    order: str | None  # 'DMY', 'MDY' or None if the column has no numeric dates
    source: str  # 'configured' | 'inferred' | 'not_needed'
    evidence: str = ""
    clarification: Clarification | None = None


@dataclass(frozen=True)
class TemporalResult:
    """Parsed timestamp/date plus the information needed to audit it."""

    utc: datetime | None = None  # timestamps only
    value_date: date | None = None  # dates only
    tz_source: str = ""  # e.g. 'explicit:+01:00', 'assumed:Africa/Lagos', 'assumed:UTC'
    error: str | None = None
    warnings: tuple[str, ...] = ()
    message: str = ""


def _classify(value: str) -> tuple[str, re.Match[str]] | None:
    for kind, pattern in (("iso", _ISO), ("numeric", _NUMERIC), ("text", _TEXT_DMY), ("text", _TEXT_MDY)):
        m = pattern.match(value)
        if m:
            return kind, m
    return None


def resolve_date_order(values: Iterable[str], configured: str, *, field_name: str) -> DateOrderDecision:
    """Decide day-first vs month-first for a column of date strings.

    Only 'numeric' dates like 04/07/2026 are ambiguous: is it 4 July or April 7?
    Mathematically, a reading is impossible if its month component exceeds 12.
    Let A = values whose FIRST part > 12 (so must be day-first) and B = values
    whose SECOND part > 12 (must be month-first).

        configured DMY/MDY      -> use it (merchant confirmed)
        auto, A and B non-empty -> contradiction  -> ask (C_DATE_ORDER_CONFLICT)
        auto, A non-empty only  -> DMY inferred   (evidence recorded)
        auto, B non-empty only  -> MDY inferred
        auto, both empty        -> genuinely ambiguous -> ask (C_DATE_ORDER_AMBIGUOUS)

    ISO (2026-07-04) and month-name (04-Jul-2026) values are never ambiguous.
    """
    if configured not in DATE_ORDERS:
        raise ValueError(f"date_order must be one of {DATE_ORDERS}")
    first_gt12 = second_gt12 = numeric = 0
    for raw in values:
        c = _classify((raw or "").strip())
        if c is None or c[0] != "numeric":
            continue
        numeric += 1
        a, b = int(c[1].group("a")), int(c[1].group("b"))
        first_gt12 += a > 12
        second_gt12 += b > 12
    if numeric == 0:
        return DateOrderDecision(None, "not_needed")
    if configured != "auto":
        return DateOrderDecision(configured, "configured", f"{numeric} numeric dates")
    evidence = {"numeric_dates": numeric, "first_part_gt_12": first_gt12, "second_part_gt_12": second_gt12}
    if first_gt12 and second_gt12:
        return DateOrderDecision(None, "inferred", clarification=Clarification(
            "C_DATE_ORDER_CONFLICT",
            f"Column '{field_name}' has dates only valid day-first ({first_gt12}) and others only valid "
            f"month-first ({second_gt12}). Which order does this file use?",
            field=field_name, options=("DMY", "MDY"), evidence=evidence))
    if first_gt12:
        return DateOrderDecision("DMY", "inferred",
                                 f"{first_gt12} of {numeric} numeric dates have a first part > 12")
    if second_gt12:
        return DateOrderDecision("MDY", "inferred",
                                 f"{second_gt12} of {numeric} numeric dates have a second part > 12")
    return DateOrderDecision(None, "inferred", clarification=Clarification(
        "C_DATE_ORDER_AMBIGUOUS",
        f"Every date in column '{field_name}' is valid both as day/month and month/day "
        f"(e.g. 04/07/2026 = 4 July or April 7). Which order does this file use?",
        field=field_name, options=("DMY", "MDY"), evidence=evidence))


def parse_temporal(raw: str, *, order: str | None, default_tz: str | None, want: str) -> TemporalResult:
    """Parse one date/time string.

    Args:
        raw: Cell text.
        order: 'DMY'/'MDY' for numeric dates (from resolve_date_order).
        default_tz: IANA zone applied ONLY when the value carries no offset.
        want: 'timestamp' (returns a UTC instant) or 'date' (returns a calendar date).

    Timezone audit: tz_source records *why* an instant is what it is:
    'explicit:+00:00' (offset in the data) or 'assumed:UTC' (configuration).
    """
    text = (raw or "").strip()
    err = "E_TS_FORMAT" if want == "timestamp" else "E_DATE_FORMAT"
    c = _classify(text)
    if c is None:
        return TemporalResult(error=err, message="Unrecognised date/time format")
    kind, m = c
    warnings: list[str] = []
    try:
        if kind == "iso":
            y, mo, d = int(m.group("y")), int(m.group("m")), int(m.group("d"))
        elif kind == "numeric":
            if order not in ("DMY", "MDY"):
                return TemporalResult(error=err, message="Day/month order not established")
            a, b = int(m.group("a")), int(m.group("b"))
            d, mo = (a, b) if order == "DMY" else (b, a)
            y = int(m.group("y"))
        else:
            token = m.group("mon").lower()
            if token[:3] not in _MONTHS or (len(token) > 3 and token not in _FULL_MONTHS):
                return TemporalResult(error=err, message="Unknown month name")
            mo, d, y = _MONTHS[token[:3]], int(m.group("d")), int(m.group("y"))
        if y < 100:
            y += 2000
            warnings.append("W_TWO_DIGIT_YEAR")
        calendar_date = date(y, mo, d)
    except ValueError:
        return TemporalResult(error=err, message="Not a valid calendar date")

    if want == "date":
        return TemporalResult(value_date=calendar_date, warnings=tuple(warnings))

    hour = minute = second = micro = 0
    if m.group("H") is None:
        warnings.append("W_TS_DATE_ONLY")
    else:
        hour, minute = int(m.group("H")), int(m.group("M"))
        second = int(m.group("S") or 0)
        micro = int((m.group("f") or "0").ljust(6, "0"))
        ampm = (m.group("ampm") or "").replace(".", "").upper()
        if ampm:
            if not 1 <= hour <= 12:
                return TemporalResult(error=err, message="12-hour clock hour out of range")
            hour = hour % 12 + (12 if ampm == "PM" else 0)
    try:
        naive = datetime(calendar_date.year, calendar_date.month, calendar_date.day, hour, minute, second, micro)
    except ValueError:
        return TemporalResult(error=err, message="Not a valid time of day")

    tz_text = m.group("tz")
    if tz_text:
        tzinfo = _offset(tz_text)
        source = f"explicit:{_fmt_offset(tzinfo)}"
    else:
        if not default_tz:
            return TemporalResult(error="E_TS_TIMEZONE_UNKNOWN", message="No offset and no configured timezone")
        tzinfo = zone(default_tz)
        source = f"assumed:{default_tz}"
    aware = naive.replace(tzinfo=tzinfo)
    return TemporalResult(utc=aware.astimezone(timezone.utc), tz_source=source, warnings=tuple(warnings))


def _offset(text: str) -> timezone:
    t = text.upper()
    if t in ("Z", "UTC", "GMT"):
        return timezone.utc
    sign = 1 if t[0] == "+" else -1
    digits = t[1:].replace(":", "")
    return timezone(sign * timedelta(hours=int(digits[:2]), minutes=int(digits[2:])))


def _fmt_offset(tz: timezone) -> str:
    off = tz.utcoffset(None) or timedelta(0)
    total = int(off.total_seconds() // 60)
    sign = "+" if total >= 0 else "-"
    return f"{sign}{abs(total) // 60:02d}:{abs(total) % 60:02d}"


def zone(name: str) -> ZoneInfo:
    """Load an IANA timezone, with a clear error if it is misconfigured."""
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(f"Unknown timezone in configuration: {name!r}") from exc


def business_date(utc: datetime, business_tz: str) -> date:
    """Calendar date of an instant in the business timezone (Africa/Lagos)."""
    return utc.astimezone(zone(business_tz)).date()


# =========================================================================== #
# References, enums, masking
# =========================================================================== #
_REF_STRIP = re.compile(r"[\s\-/]")
_REF_SCIENTIFIC = re.compile(r"^\d(?:\.\d+)?E\+\d+$", re.IGNORECASE)


def normalize_reference(raw: str) -> str:
    """Comparison form of an identifier: trimmed, upper-case, spaces/'-'/'/' removed.

    Leading zeros are KEPT ('012345678901' stays 12 characters). The raw form
    is stored alongside; this form is only for comparison.
    """
    return _REF_STRIP.sub("", (raw or "").strip().upper())


def looks_scientific(raw: str) -> bool:
    """True for '1.23457E+11', what Excel shows when it turns an RRN into a number."""
    return bool(_REF_SCIENTIFIC.match((raw or "").strip()))


def mask_account(raw: str) -> str:
    """Mask an account identifier to its last 4 digits: '0123456789' -> '******6789'."""
    digits = re.sub(r"\D", "", raw or "")
    return "******" + digits[-4:] if len(digits) >= 4 else "******"


def map_payment_method(raw: str, aliases: Mapping[str, str], canonical: Iterable[str]) -> str | None:
    """Case-insensitive mapping of a sales payment-method label; None if unknown."""
    key = " ".join((raw or "").strip().lower().split())
    lookup = {c.lower(): c for c in canonical}
    lookup.update({k.lower(): v for k, v in aliases.items()})
    return lookup.get(key)


def map_provider(raw: str, provider_codes: Iterable[str]) -> str | None:
    """Match a provider label to a configured code ignoring case/spaces/punctuation."""
    key = re.sub(r"[^A-Z0-9]", "", (raw or "").upper())
    for code in provider_codes:
        if re.sub(r"[^A-Z0-9]", "", code.upper()) == key:
            return code
    return None
