"""Row-level validation: raw text row -> canonical typed record + issues.

For every data row we produce:
  * a canonical record dict (typed values, kobo amounts, UTC instants, raw
    timestamp text and timezone source kept for audit), and
  * a list of Issue objects (E_* rejects the row, W_* flags it).

Rules implement docs/04 §5. Nothing here deletes or skips a row: the
pipeline decides accepted/rejected purely from issue severities.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from etl.issues import Issue, Severity
from etl.normalization import (
    AmountResult, business_date, looks_scientific, map_payment_method, map_provider, mask_account,
    normalize_reference, parse_amount, parse_temporal,
)
from etl.profiles import MappingProfile
from etl.schemas import IDENTIFIER_FIELDS, ONE_OF, SCHEMAS, kobo_column
from utils.config import ProviderConfig

CANONICAL_METHODS = ("POS", "Transfer", "Cash")


@dataclass
class ValidationContext:
    profile: MappingProfile
    providers: Mapping[str, ProviderConfig]
    method_aliases: Mapping[str, str]
    business_tz: str
    date_orders: Mapping[str, str | None]  # field -> 'DMY' | 'MDY' | None
    period: tuple[date, date] | None = None


@dataclass
class RowInput:
    source_row: int
    source_line: int
    values: dict[str, str]  # canonical field -> raw text (from column or constant)
    cell_types: dict[str, str]
    pre_issues: list[Issue] = field(default_factory=list)


@dataclass
class RowOutcome:
    record: dict[str, Any]
    issues: list[Issue]

    @property
    def rejected(self) -> bool:
        return any(i.severity is Severity.ERROR for i in self.issues)


class _RowBuilder:
    """Collects typed values and issues for one row."""

    def __init__(self, row: RowInput, ctx: ValidationContext) -> None:
        self.row, self.ctx = row, ctx
        self.rec: dict[str, Any] = {}
        self.issues: list[Issue] = list(row.pre_issues)

    def issue(self, code: str, message: str, fname: str | None = None, raw: str = "") -> None:
        self.issues.append(Issue(code, message, self.row.source_row, fname, raw))

    def raw(self, fname: str) -> str:
        return self.row.values.get(fname, "")

    def text(self, fname: str, required: bool) -> str:
        value = self.raw(fname).strip()
        if required and not value:
            self.issue("E_REQUIRED", f"{fname} is required", fname)
        self.rec[fname] = value
        return value

    def reference(self, fname: str, required: bool) -> str:
        raw = self.raw(fname)
        value = raw.strip()
        if required and not value:
            self.issue("E_REQUIRED", f"{fname} is required", fname)
        if value and fname in IDENTIFIER_FIELDS and self.row.cell_types.get(fname) == "number":
            self.issue("W_NUMERIC_IDENTIFIER", f"{fname} was a numeric Excel cell", fname, raw)
        if value and looks_scientific(value):
            self.issue("W_REFERENCE_SCIENTIFIC", f"{fname} is in scientific notation", fname, raw)
        self.rec[fname] = value
        self.rec[f"{fname}_norm"] = normalize_reference(value)
        return value

    def amount(self, fname: str, required: bool) -> AmountResult:
        raw = self.raw(fname)
        res = parse_amount(raw, cell_type=self.row.cell_types.get(fname, "text"))
        if res.error:
            self.issue(res.error, f"{fname}: {res.message}", fname, raw)
        elif res.is_empty and required:
            self.issue("E_REQUIRED", f"{fname} is required", fname)
        if res.warning:
            self.issue(res.warning, f"{fname}: rounded to the kobo", fname, raw)
        self.rec[kobo_column(fname)] = res.kobo
        return res

    def positive(self, fname: str, res: AmountResult) -> None:
        if res.kobo is not None and res.kobo <= 0:
            self.issue("E_AMOUNT_NONPOSITIVE", f"{fname} must be greater than zero", fname, self.raw(fname))
            self.rec[kobo_column(fname)] = None

    def magnitude(self, fname: str, res: AmountResult, conflict_marker: str) -> int | None:
        """Debit/fee style column: negative sign means 'this much out' -> magnitude + warning."""
        if res.kobo is None:
            return None
        if res.marker == conflict_marker:
            self.issue("E_AMOUNT_SIGN_CONFLICT", f"{fname} carries a {conflict_marker} marker", fname, self.raw(fname))
            self.rec[kobo_column(fname)] = None
            return None
        value = abs(res.kobo)
        if res.kobo < 0:
            self.issue("W_NEGATIVE_SIGN_NORMALISED", f"{fname} negative sign read as magnitude", fname, self.raw(fname))
        self.rec[kobo_column(fname)] = value
        return value

    def timestamp(self, fname: str, required: bool, default_tz: str | None, main: bool = False) -> None:
        raw = self.raw(fname).strip()
        self.rec[f"{fname}_raw"] = raw
        self.rec[f"{fname}_utc"] = None
        self.rec[f"{fname}_tz_source"] = ""
        if main:
            self.rec["business_date"] = None
        if not raw:
            if required:
                self.issue("E_REQUIRED", f"{fname} is required", fname)
            return
        r = parse_temporal(raw, order=self.ctx.date_orders.get(fname), default_tz=default_tz, want="timestamp")
        if r.error:
            self.issue(r.error, f"{fname}: {r.message}", fname, raw)
            return
        for w in r.warnings:
            self.issue(w, f"{fname}: {w}", fname, raw)
        assert r.utc is not None
        self.rec[f"{fname}_utc"] = r.utc
        self.rec[f"{fname}_tz_source"] = r.tz_source
        if main:
            bdate = business_date(r.utc, self.ctx.business_tz)
            self.rec["business_date"] = bdate
            self.period_check(bdate, fname)

    def date_field(self, fname: str, required: bool) -> None:
        raw = self.raw(fname).strip()
        self.rec[f"{fname}_raw"] = raw
        self.rec[fname] = None
        if not raw:
            if required:
                self.issue("E_REQUIRED", f"{fname} is required", fname)
            return
        r = parse_temporal(raw, order=self.ctx.date_orders.get(fname), default_tz=None, want="date")
        if r.error:
            self.issue(r.error, f"{fname}: {r.message}", fname, raw)
            return
        for w in r.warnings:
            self.issue(w, f"{fname}: {w}", fname, raw)
        self.rec[fname] = r.value_date
        assert r.value_date is not None
        self.period_check(r.value_date, fname)

    def period_check(self, d: date, fname: str) -> None:
        if self.ctx.period and not (self.ctx.period[0] <= d <= self.ctx.period[1]):
            self.issue("W_OUT_OF_PERIOD", f"{fname} outside the declared period", fname, d.isoformat())

    def one_of(self, source: str) -> None:
        for group in ONE_OF.get(source, ()):
            if not any(self.raw(f).strip() for f in group):
                self.issue("E_REQUIRED_ONE_OF", f"One of {' / '.join(group)} is required")


# --------------------------------------------------------------------------- per source
def _sales(b: _RowBuilder) -> None:
    b.reference("sale_id", True)
    b.timestamp("transaction_timestamp", True, b.ctx.profile.default_timezone, main=True)
    b.text("branch_name", True)
    b.text("cashier_id", True)
    raw_method = b.raw("payment_method").strip()
    b.rec["payment_method_raw"] = raw_method
    method = map_payment_method(raw_method, b.ctx.method_aliases, CANONICAL_METHODS) if raw_method else None
    if not raw_method:
        b.issue("E_REQUIRED", "payment_method is required", "payment_method")
    elif method is None:
        b.issue("E_METHOD_UNKNOWN", "payment_method not recognised", "payment_method", raw_method)
    b.rec["payment_method"] = method
    b.positive("expected_amount_ngn", b.amount("expected_amount_ngn", True))
    b.text("reference_note", False)
    b.reference("payment_reference", False)
    b.reference("terminal_id", False)


def _pos(b: _RowBuilder) -> None:
    raw_provider = b.raw("payment_provider").strip()
    b.rec["payment_provider_raw"] = raw_provider
    provider_code = map_provider(raw_provider, b.ctx.providers) if raw_provider else None
    if not raw_provider:
        b.issue("E_REQUIRED", "payment_provider is required", "payment_provider")
    elif provider_code is None:
        b.issue("E_PROVIDER_UNKNOWN", "payment_provider not configured", "payment_provider", raw_provider)
    b.rec["payment_provider"] = provider_code
    provider = b.ctx.providers.get(provider_code) if provider_code else None

    b.reference("transaction_id", False)
    b.reference("terminal_id", True)
    rrn = b.reference("rrn", False)
    b.one_of("pos")
    if rrn and not (len(rrn) == 12 and rrn.isdigit()):
        b.issue("W_RRN_FORMAT", "RRN is not 12 digits", "rrn", rrn)

    tz = b.ctx.profile.default_timezone
    if tz == "provider":
        tz = provider.default_timezone if provider else None
    b.timestamp("transaction_time", True, tz, main=True)
    b.timestamp("settlement_time", False, tz)

    gross = b.amount("gross_amount_ngn", True)
    b.positive("gross_amount_ngn", gross)
    fee = b.magnitude("fee_deducted_ngn", b.amount("fee_deducted_ngn", False), "CR")
    net_res = b.amount("net_settled_ngn", False)
    b.positive("net_settled_ngn", net_res)
    net = b.rec.get("net_settled_kobo")

    raw_status = b.raw("status").strip()
    b.rec["status_raw"] = raw_status
    status = None
    if not raw_status:
        b.issue("E_REQUIRED", "status is required", "status")
    elif provider is not None:
        status = provider.status_map.get(raw_status)
        if status is None:
            b.issue("E_STATUS_UNMAPPED", f"status not in {provider.code} status map", "status", raw_status)
    b.rec["status"] = status

    g = b.rec.get("gross_amount_kobo")
    if g is not None and fee is not None and net is not None and g - fee != net:
        b.issue("W_NET_MISMATCH", "gross - fee does not equal net", "net_settled_ngn")
    if status == "SETTLED" and (b.rec.get("settlement_time_utc") is None or fee is None or net is None):
        b.issue("W_SETTLED_INCOMPLETE", "SETTLED without settlement time, fee or net")
    t0, t1 = b.rec.get("transaction_time_utc"), b.rec.get("settlement_time_utc")
    if t0 and t1 and t1 < t0:
        b.issue("W_TS_ORDER", "settlement_time before transaction_time", "settlement_time")


def _bank(b: _RowBuilder) -> None:
    b.reference("bank_ref", True)
    b.date_field("value_date", True)
    b.text("narration", True)
    credit = debit = None
    if b.ctx.profile.amount_mode == "separate":
        c_res = b.amount("credit_amount_ngn", False)
        d_res = b.amount("debit_amount_ngn", False)
        if c_res.kobo is not None and (c_res.kobo < 0 or c_res.marker == "DR"):
            b.issue("E_AMOUNT_SIGN_CONFLICT", "credit column holds a negative/DR amount", "credit_amount_ngn",
                    b.raw("credit_amount_ngn"))
        elif c_res.kobo is not None:
            credit = c_res.kobo
        debit = b.magnitude("debit_amount_ngn", d_res, "CR")
    else:
        a_res = b.amount("amount_ngn", True)
        indicator = b.raw("dr_cr").strip().upper().rstrip(".")
        b.rec["dr_cr_raw"] = b.raw("dr_cr").strip()
        if indicator and indicator not in ("DR", "CR", "D", "C"):
            b.issue("E_AMOUNT_SIGN_CONFLICT", "dr_cr indicator not DR/CR", "dr_cr", indicator)
        elif a_res.kobo is not None:
            ind = {"D": "DR", "C": "CR"}.get(indicator, indicator) or None
            cell_says_debit = a_res.kobo < 0
            if ind and a_res.marker and ind != a_res.marker:
                b.issue("E_AMOUNT_SIGN_CONFLICT", "dr_cr column contradicts amount marker", "amount_ngn")
            elif ind == "CR" and a_res.negative_sign:
                b.issue("E_AMOUNT_SIGN_CONFLICT", "CR indicator with a negative amount", "amount_ngn")
            elif ind == "DR" or (ind is None and cell_says_debit):
                debit = abs(a_res.kobo)
            else:
                credit = abs(a_res.kobo)
    # zero in the unused column is common ("0.00"): treat as empty
    credit = credit or None
    debit = debit or None
    b.rec["credit_amount_kobo"], b.rec["debit_amount_kobo"] = credit, debit
    b.rec.pop("amount_kobo", None)
    if not any(i.severity is Severity.ERROR and i.field in ("credit_amount_ngn", "debit_amount_ngn", "amount_ngn",
                                                            "dr_cr") for i in b.issues):
        if credit and debit:
            b.issue("E_DRCR_BOTH", "line has both credit and debit")
        elif not credit and not debit:
            b.issue("E_DRCR_NONE", "line has neither credit nor debit")
    bal = b.amount("balance_ngn", False)  # balances may legitimately be negative (overdraft)
    b.rec["balance_kobo"] = bal.kobo
    b.text("bank_name", True)
    raw_acct = b.raw("account_identifier").strip()
    if not raw_acct:
        b.issue("E_REQUIRED", "account_identifier is required", "account_identifier")
    b.rec["account_masked"] = mask_account(raw_acct) if raw_acct else ""


_BUILDERS = {"sales": _sales, "pos": _pos, "bank": _bank}


def validate_row(source_type: str, row: RowInput, ctx: ValidationContext) -> RowOutcome:
    """Normalise and validate one row of ``source_type``."""
    builder = _RowBuilder(row, ctx)
    _BUILDERS[source_type](builder)
    return RowOutcome(builder.rec, builder.issues)


def check_balance_continuity(rows: list[tuple[int, str, int | None, int | None, int | None]]) -> tuple[list[Issue], str]:
    """Check running balances per account; detect oldest-first vs newest-first order.

    Input tuples: (source_row, account, credit_kobo, debit_kobo, balance_kobo) in
    file order, accepted rows only.

    Oldest-first expects    bal[i] = bal[i-1] + credit[i] - debit[i]
    Newest-first expects    bal[i] = bal[i+1] + credit[i] - debit[i]
    We count breaks under both readings and use the one with fewer breaks.

    Worked example (oldest-first): balances 100,000 -> 115,000 with a credit of
    15,000 on the second line: 100,000 + 15,000 - 0 = 115,000, continuous.

    Returns (issues, order) where order is 'ascending', 'descending' or 'n/a'.
    """
    by_acct: dict[str, list[tuple[int, int, int, int]]] = {}
    for src, acct, cr, dr, bal in rows:
        if bal is None:
            continue
        by_acct.setdefault(acct, []).append((src, cr or 0, dr or 0, bal))
    if not by_acct:
        return [], "n/a"

    def breaks(seq: list[tuple[int, int, int, int]]) -> list[int]:
        return [seq[i][0] for i in range(1, len(seq)) if seq[i][3] != seq[i - 1][3] + seq[i][1] - seq[i][2]]

    asc = {a: breaks(s) for a, s in by_acct.items()}
    desc = {a: breaks(list(reversed(s))) for a, s in by_acct.items()}
    n_asc = sum(len(v) for v in asc.values())
    n_desc = sum(len(v) for v in desc.values())
    order, chosen = ("ascending", asc) if n_asc <= n_desc else ("descending", desc)
    issues = [Issue("W_BALANCE_BREAK", "balance does not follow from the adjacent line", src, "balance_ngn")
              for v in chosen.values() for src in v]
    return issues, order


def all_record_columns(source_type: str) -> list[str]:
    """Stable column order for the canonical records DataFrame."""
    cols: list[str] = []
    for f in SCHEMAS[source_type]:
        if f.kind == "reference":
            cols += [f.name, f"{f.name}_norm"]
        elif f.kind == "amount":
            if source_type == "bank" and f.name == "amount_ngn":
                continue
            cols.append(kobo_column(f.name))
        elif f.kind == "timestamp":
            cols += [f"{f.name}_raw", f"{f.name}_utc", f"{f.name}_tz_source"]
            if f.name in ("transaction_timestamp", "transaction_time"):
                cols.append("business_date")
        elif f.kind == "date":
            cols += [f"{f.name}_raw", f.name]
        elif f.kind in ("method", "status", "provider"):
            cols += [f"{f.name}_raw", f.name]
        elif f.kind == "account":
            cols.append("account_masked")
        elif f.kind == "drcr":
            cols.append("dr_cr_raw")
        else:
            cols.append(f.name)
    return cols
