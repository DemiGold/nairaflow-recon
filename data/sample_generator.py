"""NairaFlow Recon — deterministic sample-data generator.

Simulates four months of trading for a fictional four-branch Lagos retailer
("SAMPLE MART LTD") that is paid by cash, bank transfer and POS card payments
through three fictional providers, and banks with two fictional banks.

It writes three *business* files, which are what a merchant would upload:

    store_sales.csv      internal sales records (Source A)
    pos_logs.csv         POS transaction/settlement report (Source B)
    bank_statement.csv   bank statement lines for two accounts (Source C)

and, in a separate ``ground_truth/`` folder, the hidden truth about how those
records relate and which discrepancies were deliberately injected. The ground
truth exists ONLY for automated testing and evaluation; the reconciliation
engine must never read it.

Design rules (see docs/04_DATA_ENGINEERING_SPEC.md and docs/10_TESTING_AND_VALIDATION.md):

* Determinism: every random draw comes from one ``numpy.random.Generator``
  seeded by ``--seed``, consumed in a fixed order. No wall-clock time, no
  iteration over unordered sets. Same seed + same version => identical bytes.
* Exactness: all money is integer kobo; output strings are formatted from
  integers, never from floats.
* Independence: this module defines its own "true world" (providers, fees,
  lags). ``config/providers.toml`` is the sample merchant's configuration of
  the same world; a test asserts they agree, so a bug in one is not silently
  mirrored in the other.

Usage:
    python -m data.sample_generator --seed 20260701 --output-dir data/generated
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Sequence

import numpy as np

if __package__ in (None, ""):  # allow `python data/sample_generator.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.logging_setup import configure_logging, get_logger  # noqa: E402
from utils.money import FeeSchedule, kobo_to_naira_str  # noqa: E402

GENERATOR_VERSION = "1.0.0"
WAT = timezone(timedelta(hours=1), name="WAT")  # Nigeria: UTC+1, no DST
UTC = timezone.utc
BUSINESS_NAME = "SAMPLE MART LTD"

log = get_logger("sample_generator")

# --------------------------------------------------------------------------- #
# Output schemas (business files). Ground truth is written separately.
# --------------------------------------------------------------------------- #
SALES_COLUMNS = [
    "sale_id", "transaction_timestamp", "branch_name", "cashier_id", "payment_method",
    "expected_amount_ngn", "reference_note", "payment_reference", "terminal_id",
]
POS_COLUMNS = [
    "transaction_id", "terminal_id", "rrn", "transaction_time", "settlement_time",
    "gross_amount_ngn", "fee_deducted_ngn", "net_settled_ngn", "status", "payment_provider",
]
BANK_COLUMNS = [
    "bank_ref", "value_date", "narration", "credit_amount_ngn", "debit_amount_ngn",
    "balance_ngn", "bank_name", "account_identifier",
]

# --------------------------------------------------------------------------- #
# The simulated world
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, eq=False)
class ProviderSpec:
    """True behaviour of a fictional provider in the simulation."""

    code: str
    letter: str
    fee_schedule: FeeSchedule
    settlement_mode: str  # per_transaction | terminal_daily_batch | merchant_daily_batch
    settlement_lag_business_days: int
    status_labels: dict[str, str]  # internal status -> native export label
    export_utc_offset_hours: int
    provides_transaction_id: bool
    account_key: str
    merchant_id: str


SAMPLE_PROVIDERS: dict[str, ProviderSpec] = {
    "LAGOONPAY": ProviderSpec(
        code="LAGOONPAY", letter="L",
        fee_schedule=FeeSchedule(Decimal("0.50"), min_fee_kobo=0, cap_kobo=10_000),
        settlement_mode="per_transaction", settlement_lag_business_days=0,
        status_labels={"APPROVED": "APPROVED", "SETTLED": "SETTLED", "FAILED": "DECLINED",
                       "REVERSED": "REVERSED", "PENDING": "PENDING"},
        export_utc_offset_hours=1, provides_transaction_id=True,
        account_key="ACC_A", merchant_id="LGP-M-30117",
    ),
    "SAVANNAPOS": ProviderSpec(
        code="SAVANNAPOS", letter="S",
        fee_schedule=FeeSchedule(Decimal("0.60"), min_fee_kobo=1_000, cap_kobo=15_000),
        settlement_mode="terminal_daily_batch", settlement_lag_business_days=1,
        status_labels={"APPROVED": "Successful", "SETTLED": "Paid", "FAILED": "Failed",
                       "REVERSED": "Reversal", "PENDING": "Processing"},
        export_utc_offset_hours=1, provides_transaction_id=True,
        account_key="ACC_B", merchant_id="SVP-0042871",
    ),
    "HARMATTANPAY": ProviderSpec(
        code="HARMATTANPAY", letter="H",
        fee_schedule=FeeSchedule(Decimal("0.45"), min_fee_kobo=2_000, cap_kobo=20_000),
        settlement_mode="merchant_daily_batch", settlement_lag_business_days=1,
        status_labels={"APPROVED": "approved", "SETTLED": "settled", "FAILED": "failed",
                       "REVERSED": "reversed", "PENDING": "pending"},
        export_utc_offset_hours=0, provides_transaction_id=False,
        account_key="ACC_B", merchant_id="004512",
    ),
}


@dataclass(frozen=True)
class Account:
    key: str
    bank_name: str
    masked_identifier: str
    ref_prefix: str
    opening_balance_kobo: int
    monthly_salary_kobo: int


ACCOUNTS: dict[str, Account] = {
    "ACC_A": Account("ACC_A", "ATLANTIC DEMO BANK", "******4821", "ATL", 235_000_000, 65_000_000),
    "ACC_B": Account("ACC_B", "NIGER DEMO BANK", "******7390", "NGR", 118_050_000, 60_000_000),
}


@dataclass(frozen=True)
class Branch:
    name: str
    code: str
    size_factor: float
    clock_skew_seconds: int  # store system clock error vs true time
    account_key: str  # where customer transfers and cash deposits land
    n_cashiers: int
    terminal_layout: tuple[tuple[str, int], ...]  # (provider, count)


BRANCHES: tuple[Branch, ...] = (
    Branch("Ikeja", "IKJ", 1.20, 95, "ACC_A", 3, (("LAGOONPAY", 2), ("SAVANNAPOS", 1))),
    Branch("Lekki", "LKK", 1.30, -60, "ACC_B", 4, (("SAVANNAPOS", 2), ("HARMATTANPAY", 1))),
    Branch("Yaba", "YAB", 0.90, 180, "ACC_A", 3, (("LAGOONPAY", 1), ("HARMATTANPAY", 1))),
    Branch("Surulere", "SUR", 0.80, -20, "ACC_B", 3, (("HARMATTANPAY", 1), ("SAVANNAPOS", 1))),
)


@dataclass(frozen=True)
class Terminal:
    terminal_id: str
    provider: str
    branch_code: str


WEEKDAY_FACTOR = (0.90, 0.90, 0.95, 1.00, 1.15, 1.35, 0.70)  # Mon..Sun
HOURS = np.arange(8, 21)  # trading 08:00-20:59 WAT
HOUR_WEIGHTS = np.array([0.4, 0.6, 0.8, 1.0, 1.4, 1.3, 1.0, 0.9, 1.0, 1.3, 1.5, 1.2, 0.7])
HOUR_WEIGHTS = HOUR_WEIGHTS / HOUR_WEIGHTS.sum()
METHODS = ("POS", "Transfer", "Cash")
METHOD_PROBS = np.array([0.50, 0.32, 0.18])
METHOD_AMOUNT_FACTOR = {"POS": 1.0, "Transfer": 1.3, "Cash": 0.7}

FIRST_NAMES = ("ADEBAYO", "CHINEDU", "NGOZI", "AISHA", "EMEKA", "FUNKE", "IBRAHIM", "TOLULOPE",
               "BOLA", "KELECHI", "MUSA", "HALIMA", "SEGUN", "CHIOMA", "YUSUF", "BLESSING",
               "FEMI", "ZAINAB", "OBINNA", "AMAKA", "UCHE", "SADIQ", "DAMILOLA", "IFEOMA")
LAST_NAMES = ("OKAFOR", "ADEYEMI", "BELLO", "EZE", "OGUNLEYE", "ABUBAKAR", "NWOSU", "BALOGUN",
              "OKONKWO", "LAWAL", "ADELEKE", "ONYEKA", "DANJUMA", "OLAWALE", "AFOLABI", "UMAR")
SUPPLIERS = ("GREENLEAF PROVISIONS LTD", "COASTAL BEVERAGES LTD", "HEALTHLINE WHOLESALE LTD",
             "PRIME PACKAGING NIG LTD")


# --------------------------------------------------------------------------- #
# Generator configuration
# --------------------------------------------------------------------------- #
@dataclass
class GeneratorConfig:
    """Parameters of one generation run. Defaults produce the reference dataset."""

    seed: int = 20260701
    start_date: date = date(2026, 7, 1)
    end_date: date = date(2026, 10, 31)
    base_daily_sales_per_branch: float = 7.5
    public_holidays: tuple[date, ...] = (date(2026, 10, 1),)
    failed_attempt_probability: float = 0.04
    # Deliberately injected scenarios (counts)
    n_unverified_transfers: int = 15
    n_transfer_amount_mismatches: int = 6
    n_unrecorded_transfers: int = 10
    n_unsettled_pos: int = 12
    n_missing_settlement_credits: int = 8
    n_fee_anomalies: int = 10
    n_reversed_but_recorded: int = 6
    n_delayed_settlements: int = 10
    n_duplicate_pos_rows: int = 5
    n_duplicate_sale_entries: int = 6
    n_legitimate_near_duplicates: int = 8
    n_duplicate_settlement_credits: int = 2
    n_unexplained_debits: int = 4
    # Scenarios are only injected into transactions at least this many days
    # before the period end, so they are unambiguous (not merely "pending").
    injection_cutoff_days: int = 7

    def validate(self) -> None:
        if self.end_date < self.start_date:
            raise ValueError("end_date must not precede start_date")
        if (self.end_date - self.start_date).days < 28:
            raise ValueError("period must cover at least 28 days")
        if self.base_daily_sales_per_branch <= 0:
            raise ValueError("base_daily_sales_per_branch must be positive")


# --------------------------------------------------------------------------- #
# Internal record types (carry hidden truth fields; never written verbatim)
# --------------------------------------------------------------------------- #
@dataclass
class Sale:
    uid: int
    true_time: datetime  # when the customer actually paid
    sale_ts: datetime  # what the store system recorded (clock skew + entry delay)
    branch: Branch
    cashier_id: str
    method: str
    amount_kobo: int
    terminal: Terminal | None = None
    customer: tuple[str, str] = ("", "")
    reference_note: str = ""
    payment_reference: str = ""
    show_terminal: bool = False
    sale_id: str = ""
    label: str = ""
    duplicate_of: "Sale | None" = None
    twin_of: "Sale | None" = None
    injection: str = ""
    bank_line: "BankLine | None" = None
    session_id: str = ""


@dataclass
class PosTxn:
    uid: int
    terminal: Terminal
    rrn: str
    txn_time: datetime
    gross_kobo: int
    sale: Sale | None
    status: str = "APPROVED"  # internal
    origin: str = "sale_payment"  # sale_payment | failed_attempt
    transaction_id: str = ""
    settlement_time: datetime | None = None
    fee_kobo: int | None = None
    net_kobo: int | None = None
    injection: str = ""
    fee_anomaly_kind: str = ""
    settlement_truth: str = ""
    batch_key: tuple | None = None
    bank_line: "BankLine | None" = None
    duplicate_row: bool = False


@dataclass
class BankLine:
    seq: int
    account_key: str
    posted_at: datetime
    narration: str
    credit_kobo: int
    debit_kobo: int
    origin: str
    computed: str = ""  # supplier | salary | sms  (amount computed in balance pass)
    pos_members: list[PosTxn] = field(default_factory=list)
    sales: list[Sale] = field(default_factory=list)
    group_id: str = ""
    duplicate_of: "BankLine | None" = None
    bank_ref: str = ""
    balance_kobo: int = 0
    dropped: bool = False


@dataclass
class GenerationResult:
    output_dir: Path
    files: dict[str, Path]
    summary: dict[str, Any]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _fmt_ts(dt: datetime, offset_hours: int = 1) -> str:
    return dt.astimezone(timezone(timedelta(hours=offset_hours))).isoformat(timespec="seconds")


def _money(kobo: int | None) -> str:
    return "" if kobo is None else kobo_to_naira_str(kobo)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


class SampleDataGenerator:
    """Builds the simulated world and writes business files + ground truth."""

    def __init__(self, config: GeneratorConfig) -> None:
        config.validate()
        self.cfg = config
        self.rng = np.random.default_rng(config.seed)
        self.period_start = datetime.combine(config.start_date, time(0, 0), WAT)
        self.period_end = datetime.combine(config.end_date, time(23, 59, 59), WAT)
        self.injection_cutoff = config.end_date - timedelta(days=config.injection_cutoff_days)
        self.holidays = set(config.public_holidays)
        self.terminals: list[Terminal] = []
        self.branch_terminals: dict[str, list[Terminal]] = {}
        self.sales: list[Sale] = []
        self.pos: list[PosTxn] = []
        self.bank: list[BankLine] = []
        self._uid = 0
        self._bank_seq = 0
        self._rrns: set[str] = set()
        self._build_terminals()

    # ------------------------------------------------------------------ utils
    def _next_uid(self) -> int:
        self._uid += 1
        return self._uid

    def _ri(self, low: int, high_inclusive: int) -> int:
        return int(self.rng.integers(low, high_inclusive + 1))

    def _pick_one(self, seq: Sequence[Any]) -> Any:
        return seq[int(self.rng.integers(0, len(seq)))]

    def _pick_many(self, candidates: list[Any], n: int, used: set[int], what: str) -> list[Any]:
        """Choose n distinct candidates (by uid) not already used; deterministic."""
        pool = [c for c in candidates if c.uid not in used]
        if len(pool) < n:
            raise RuntimeError(f"Not enough eligible records to inject {n} x {what} (have {len(pool)})")
        idx = sorted(self.rng.choice(len(pool), size=n, replace=False).tolist())
        chosen = [pool[i] for i in idx]
        used.update(c.uid for c in chosen)
        return chosen

    def is_business_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self.holidays

    def next_business_day(self, d: date, n: int = 1) -> date:
        cur = d
        for _ in range(max(n, 1)):
            cur += timedelta(days=1)
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
        return cur

    def _new_rrn(self) -> str:
        while True:
            rrn = f"{int(self.rng.integers(0, 10**12)):012d}"
            if rrn not in self._rrns:
                self._rrns.add(rrn)
                return rrn

    def _session_id(self, when: datetime) -> str:
        """30-digit NIP-style session id (fictional structure)."""
        tail = f"{int(self.rng.integers(0, 10**12)):012d}"
        return "000013" + when.astimezone(WAT).strftime("%y%m%d%H%M%S") + tail

    def _days(self) -> list[date]:
        n = (self.cfg.end_date - self.cfg.start_date).days + 1
        return [self.cfg.start_date + timedelta(days=i) for i in range(n)]

    def _add_bank(self, account_key: str, posted_at: datetime, narration: str, credit: int,
                  debit: int, origin: str, computed: str = "") -> BankLine:
        self._bank_seq += 1
        line = BankLine(self._bank_seq, account_key, posted_at, narration, credit, debit, origin, computed)
        self.bank.append(line)
        return line

    # ------------------------------------------------------------ the world
    def _build_terminals(self) -> None:
        for br in BRANCHES:
            terms: list[Terminal] = []
            for provider, count in br.terminal_layout:
                letter = SAMPLE_PROVIDERS[provider].letter
                for n in range(1, count + 1):
                    terms.append(Terminal(f"2{letter}{br.code}{n:03d}", provider, br.code))
            self.branch_terminals[br.code] = terms
            self.terminals.extend(terms)

    # ------------------------------------------------------------- 1. sales
    def _generate_base_sales(self) -> None:
        for day in self._days():
            weekday = WEEKDAY_FACTOR[day.weekday()]
            salary = 1.25 if day.day >= 25 or day.day <= 2 else 1.0
            holiday = 0.75 if day in self.holidays else 1.0
            for br in BRANCHES:
                lam = self.cfg.base_daily_sales_per_branch * br.size_factor * weekday * salary * holiday
                for _ in range(int(self.rng.poisson(lam))):
                    self.sales.append(self._make_sale(day, br))

    def _make_sale(self, day: date, br: Branch) -> Sale:
        hour = int(self.rng.choice(HOURS, p=HOUR_WEIGHTS))
        true_time = datetime.combine(day, time(hour, self._ri(0, 59), self._ri(0, 59)), WAT)
        method = METHODS[int(self.rng.choice(3, p=METHOD_PROBS))]
        naira = float(np.exp(self.rng.normal(np.log(7500.0), 0.85))) * METHOD_AMOUNT_FACTOR[method]
        naira_int = int(np.clip(np.rint(naira / 50.0) * 50, 300, 450_000))
        entry_delay = self._ri(-30, 150)
        sale = Sale(
            uid=self._next_uid(), true_time=true_time,
            sale_ts=true_time + timedelta(seconds=br.clock_skew_seconds + entry_delay),
            branch=br, cashier_id=f"{br.code}-C{self._ri(1, br.n_cashiers):02d}",
            method=method, amount_kobo=naira_int * 100,
        )
        if method == "POS":
            terms = self.branch_terminals[br.code]
            sale.terminal = terms[int(self.rng.integers(0, len(terms)))]
            sale.show_terminal = bool(self.rng.random() < 0.85)
            sale.reference_note = self._pick_one(("POS", "card payment", "POS - Verve", "POS - Mastercard", "POS - Visa", ""))
        elif method == "Transfer":
            sale.customer = (self._pick_one(FIRST_NAMES), self._pick_one(LAST_NAMES))
            first, last = sale.customer
            sale.reference_note = self._pick_one(
                (f"Transfer - {first.title()}", "trf", f"transfer from {first.title()} {last.title()}", "Bank transfer", ""))
        else:
            sale.reference_note = self._pick_one(("cash", "Cash", ""))
        return sale

    def _inject_sale_level_scenarios(self) -> set[int]:
        """Legitimate near-duplicates and duplicate sale entries (before IDs)."""
        used: set[int] = set()
        early = [s for s in self.sales if s.true_time.date() <= self.injection_cutoff]

        # Legitimate near-duplicates: two real customers, same amount, same
        # terminal, within 90 seconds. Each has its own card payment.
        pos_early = [s for s in early if s.method == "POS"]
        for orig in self._pick_many(pos_early, self.cfg.n_legitimate_near_duplicates, used, "near-duplicate"):
            gap = self._ri(20, 90)
            twin = Sale(
                uid=self._next_uid(), true_time=orig.true_time + timedelta(seconds=gap),
                sale_ts=orig.sale_ts + timedelta(seconds=gap + self._ri(0, 10)),
                branch=orig.branch, cashier_id=orig.cashier_id, method="POS",
                amount_kobo=orig.amount_kobo, terminal=orig.terminal, show_terminal=orig.show_terminal,
                reference_note=orig.reference_note, twin_of=orig,
            )
            used.add(twin.uid)
            self.sales.append(twin)

        # Duplicate sale entries: the cashier keyed the same sale twice.
        elec_early = [s for s in early if s.method in ("POS", "Transfer")]
        for orig in self._pick_many(elec_early, self.cfg.n_duplicate_sale_entries, used, "duplicate sale entry"):
            delay = self._ri(30, 300)
            dup = Sale(
                uid=self._next_uid(), true_time=orig.true_time,
                sale_ts=orig.sale_ts + timedelta(seconds=delay),
                branch=orig.branch, cashier_id=orig.cashier_id, method=orig.method,
                amount_kobo=orig.amount_kobo, terminal=orig.terminal, show_terminal=orig.show_terminal,
                customer=orig.customer, reference_note=orig.reference_note, duplicate_of=orig,
                label="duplicate_entry", injection="duplicate_sale_entry",
            )
            used.add(dup.uid)
            self.sales.append(dup)
        return used

    def _assign_sale_ids(self) -> None:
        self.sales.sort(key=lambda s: (s.sale_ts, s.branch.code, s.uid))
        counters: Counter[tuple[str, date]] = Counter()
        for s in self.sales:
            d = s.sale_ts.astimezone(WAT).date()
            counters[(s.branch.code, d)] += 1
            s.sale_id = f"{s.branch.code}-{d:%y%m%d}-{counters[(s.branch.code, d)]:04d}"

    # --------------------------------------------------------------- 2. POS
    def _generate_pos(self) -> None:
        for s in self.sales:
            if s.method != "POS" or s.duplicate_of is not None:
                continue
            assert s.terminal is not None
            if self.rng.random() < self.cfg.failed_attempt_probability:
                self.pos.append(PosTxn(
                    uid=self._next_uid(), terminal=s.terminal, rrn=self._new_rrn(),
                    txn_time=s.true_time - timedelta(seconds=self._ri(30, 90)), gross_kobo=s.amount_kobo,
                    sale=None, status="FAILED", origin="failed_attempt", settlement_truth="failed"))
            txn = PosTxn(uid=self._next_uid(), terminal=s.terminal, rrn=self._new_rrn(),
                         txn_time=s.true_time, gross_kobo=s.amount_kobo, sale=s)
            self.pos.append(txn)
            if self.rng.random() < 0.30:
                s.payment_reference = txn.rrn  # cashier copied RRN from the slip
        # Provider transaction ids, in chronological order per provider
        counters: Counter[str] = Counter()
        for t in sorted(self.pos, key=lambda t: (t.txn_time, t.rrn)):
            spec = SAMPLE_PROVIDERS[t.terminal.provider]
            if not spec.provides_transaction_id:
                continue
            counters[spec.code] += 1
            prefix = "LGP" if spec.code == "LAGOONPAY" else "SVP"
            t.transaction_id = f"{prefix}{7_100_000_000 + counters[spec.code] * 13:010d}"

    def _inject_pos_scenarios(self, used: set[int]) -> None:
        main = [t for t in self.pos if t.origin == "sale_payment" and t.sale is not None
                and t.sale.uid not in used and t.sale.twin_of is None
                and t.txn_time.date() <= self.injection_cutoff]
        cfg = self.cfg
        for t in self._pick_many(main, cfg.n_reversed_but_recorded, used, "reversed"):
            t.injection = "reversed_but_recorded"
        for t in self._pick_many(main, cfg.n_unsettled_pos, used, "unsettled"):
            t.injection = "unsettled_overdue"
        for t in self._pick_many(main, cfg.n_missing_settlement_credits, used, "missing credit"):
            t.injection = "missing_settlement_credit"

        def fee_candidate(t: PosTxn) -> bool:
            sched = SAMPLE_PROVIDERS[t.terminal.provider].fee_schedule
            uncapped = FeeSchedule(sched.rate_percent, sched.min_fee_kobo, None).fee_for(t.gross_kobo)
            return uncapped >= sched.fee_for(t.gross_kobo) + 5_000

        fee_pool = [t for t in main if fee_candidate(t)]
        for i, t in enumerate(self._pick_many(fee_pool, cfg.n_fee_anomalies, used, "fee anomaly")):
            t.injection = "fee_anomaly"
            t.fee_anomaly_kind = "double_fee" if i % 2 == 0 else "cap_not_applied"

        lagoon = [t for t in main if t.terminal.provider == "LAGOONPAY"]
        for t in self._pick_many(lagoon, cfg.n_delayed_settlements, used, "delayed settlement"):
            t.injection = "delayed_settlement"
        for t in self._pick_many(lagoon, cfg.n_duplicate_settlement_credits, used, "duplicate credit"):
            t.injection = "duplicate_settlement_credit"
        for t in self._pick_many(main, cfg.n_duplicate_pos_rows, used, "duplicate pos row"):
            t.duplicate_row = True

        reversed_ = [t for t in main if t.injection == "reversed_but_recorded"]
        for t in reversed_:
            t.status = "REVERSED"
            t.settlement_truth = "reversed"

    def _settle_pos(self) -> None:
        """Decide each POS transaction's final status, fee and settlement time."""
        batch_time: dict[tuple, datetime] = {}
        batch_keys: set[tuple] = set()
        for t in self.pos:
            spec = SAMPLE_PROVIDERS[t.terminal.provider]
            if t.status in ("FAILED", "REVERSED") or t.injection == "unsettled_overdue":
                continue
            if spec.settlement_mode != "per_transaction":
                t.batch_key = self._batch_key(t)
                batch_keys.add(t.batch_key)
        for key in sorted(batch_keys):  # deterministic order of draws
            value_day = self.next_business_day(key[2], SAMPLE_PROVIDERS[key[0]].settlement_lag_business_days)
            batch_time[key] = datetime.combine(value_day, time(9, 30), WAT) + timedelta(minutes=self._ri(0, 150))

        for t in self.pos:
            spec = SAMPLE_PROVIDERS[t.terminal.provider]
            if t.status in ("FAILED", "REVERSED"):
                continue
            if t.injection == "unsettled_overdue":
                t.status, t.settlement_truth = "APPROVED", "approved_overdue"
                continue
            if spec.settlement_mode == "per_transaction":
                minutes = float(np.clip(np.exp(self.rng.normal(np.log(25.0), 0.8)), 2, 360))
                when = t.txn_time + timedelta(minutes=minutes)
                if t.injection == "delayed_settlement":
                    when += timedelta(days=self._ri(2, 5), minutes=self._ri(0, 300))
                when = when.replace(microsecond=0)
            else:
                assert t.batch_key is not None
                when = batch_time[t.batch_key]
            if when > self.period_end:
                t.status, t.settlement_truth = "APPROVED", "approved_pending_within_window"
                t.batch_key = None
                continue
            t.status = "SETTLED"
            t.settlement_time = when
            expected = spec.fee_schedule.fee_for(t.gross_kobo)
            if t.fee_anomaly_kind == "double_fee":
                t.fee_kobo = min(2 * expected, t.gross_kobo)
            elif t.fee_anomaly_kind == "cap_not_applied":
                t.fee_kobo = FeeSchedule(spec.fee_schedule.rate_percent, spec.fee_schedule.min_fee_kobo,
                                         None).fee_for(t.gross_kobo)
            else:
                t.fee_kobo = expected
            t.net_kobo = t.gross_kobo - t.fee_kobo
            t.settlement_truth = ("settled_credit_missing" if t.injection == "missing_settlement_credit"
                                  else "settled_credited")

    def _batch_key(self, t: PosTxn) -> tuple:
        spec = SAMPLE_PROVIDERS[t.terminal.provider]
        day = t.txn_time.astimezone(WAT).date()
        if spec.settlement_mode == "terminal_daily_batch":
            return (spec.code, t.terminal.terminal_id, day)
        return (spec.code, spec.merchant_id, day)

    # -------------------------------------------------------------- 3. bank
    def _bank_from_pos(self) -> None:
        # Per-transaction settlements
        for t in self.pos:
            spec = SAMPLE_PROVIDERS[t.terminal.provider]
            if t.status != "SETTLED" or spec.settlement_mode != "per_transaction":
                continue
            if t.injection == "missing_settlement_credit":
                continue
            assert t.settlement_time is not None and t.net_kobo is not None
            if self.rng.random() < 0.85:
                narr = f"LAGOONPAY STL RRN {t.rrn} TID {t.terminal.terminal_id}"
            else:
                narr = f"LAGOONPAY STL TID {t.terminal.terminal_id}"  # truncated: no RRN
            line = self._add_bank(spec.account_key, t.settlement_time, narr, t.net_kobo, 0, "pos_settlement_single")
            line.pos_members.append(t)
            t.bank_line = line
            if t.injection == "duplicate_settlement_credit":
                again = t.settlement_time + timedelta(days=1, hours=self._ri(1, 6))
                dup = self._add_bank(spec.account_key, again, narr, t.net_kobo, 0, "duplicate_settlement_credit")
                dup.duplicate_of = line

        # Batched settlements
        batches: dict[tuple, list[PosTxn]] = defaultdict(list)
        for t in self.pos:
            if t.status == "SETTLED" and t.batch_key is not None:
                batches[t.batch_key].append(t)
        for key in sorted(batches):
            members = sorted(batches[key], key=lambda t: (t.txn_time, t.rrn))
            credited = [t for t in members if t.injection != "missing_settlement_credit"]
            if not credited:
                continue
            provider, ident, day = key
            spec = SAMPLE_PROVIDERS[provider]
            if spec.settlement_mode == "terminal_daily_batch":
                narr = f"SAVANNAPOS SETTLEMENT TID {ident} BATCH {day:%Y%m%d}"
            else:
                narr = f"HARMATTANPAY STLMT MID {ident} {day:%d/%m/%y}"
            amount = sum(t.net_kobo or 0 for t in credited)
            line = self._add_bank(spec.account_key, members[0].settlement_time or self.period_end,
                                  narr, amount, 0, "pos_settlement_batch")
            line.pos_members.extend(credited)
            line.group_id = f"B-{provider[:3]}-{ident}-{day:%Y%m%d}"
            for t in credited:
                t.bank_line = line

    def _transfer_narration(self, first: str, last: str, session: str) -> str:
        style = int(self.rng.integers(0, 4))
        if style == 0:
            return f"NIP TRF FROM {first} {last} REF {session}"
        if style == 1:
            return f"TRF/{last} {first}/{session}"
        if style == 2:
            return f"MOBILE TRF FROM {first} {last}"
        return f"{first} {last} TRANSFER TO {BUSINESS_NAME}"

    def _bank_from_transfers(self, used: set[int]) -> None:
        transfers = [s for s in self.sales if s.method == "Transfer" and s.duplicate_of is None]
        early = [s for s in transfers if s.true_time.date() <= self.injection_cutoff]
        for s in self._pick_many(early, self.cfg.n_unverified_transfers, used, "unverified transfer"):
            s.injection = "unverified_transfer"
        for s in self._pick_many(early, self.cfg.n_transfer_amount_mismatches, used, "transfer mismatch"):
            s.injection = "transfer_amount_mismatch"

        for s in transfers:
            if s.injection == "unverified_transfer":
                s.label = "transfer_not_received"
                if self.rng.random() < 0.3:
                    s.payment_reference = self._session_id(s.true_time)  # a fake-alert reference
                continue
            if self.rng.random() < 0.97:
                posted = s.true_time + timedelta(seconds=self._ri(5, 600))
            else:
                posted = s.true_time + timedelta(seconds=self._ri(3_600, 26 * 3_600))
            s.session_id = self._session_id(posted)
            r = self.rng.random()
            if r < 0.40:
                s.payment_reference = s.session_id
            elif r < 0.50:
                s.payment_reference = s.session_id[-6:]  # partial reference
            if posted > self.period_end:
                s.label = "transfer_received_after_period"
                continue
            amount = s.amount_kobo
            if s.injection == "transfer_amount_mismatch":
                delta_naira = int(self._pick_one((-1000, -500, -100, -50, 500, 1000)))
                amount = max(amount + delta_naira * 100, 5_000)
                s.label = "transfer_received_amount_mismatch"
            else:
                s.label = "transfer_received"
            first, last = s.customer
            line = self._add_bank(s.branch.account_key, posted, self._transfer_narration(first, last, s.session_id),
                                  amount, 0, "customer_transfer")
            line.sales.append(s)
            s.bank_line = line

        # Customer transfers that were never recorded as sales
        days = [d for d in self._days() if d <= self.cfg.end_date - timedelta(days=1)]
        for _ in range(self.cfg.n_unrecorded_transfers):
            d = self._pick_one(days)
            br = self._pick_one(BRANCHES)
            when = datetime.combine(d, time(self._ri(8, 20), self._ri(0, 59), self._ri(0, 59)), WAT)
            naira = int(np.clip(np.rint(np.exp(self.rng.normal(np.log(9000.0), 0.8)) / 50) * 50, 500, 300_000))
            first, last = self._pick_one(FIRST_NAMES), self._pick_one(LAST_NAMES)
            self._add_bank(br.account_key, when, self._transfer_narration(first, last, self._session_id(when)),
                           naira * 100, 0, "unrecorded_customer_transfer")

    def _bank_cash_deposits(self) -> None:
        for br in BRANCHES:
            pending = sorted((s for s in self.sales if s.branch.code == br.code and s.method == "Cash"),
                             key=lambda s: (s.true_time, s.uid))
            idx = 0
            for d in self._days():
                if not self.is_business_day(d) or d == self.cfg.start_date:
                    continue
                cutoff = datetime.combine(d, time(0, 0), WAT)
                batch: list[Sale] = []
                while idx < len(pending) and pending[idx].true_time < cutoff:
                    batch.append(pending[idx])
                    idx += 1
                if not batch:
                    continue
                when = datetime.combine(d, time(11, 0), WAT) + timedelta(minutes=self._ri(0, 120))
                depositor = f"{self._pick_one(FIRST_NAMES)} {self._pick_one(LAST_NAMES)}"
                line = self._add_bank(br.account_key, when, f"CASH DEPOSIT {br.name.upper()} BRANCH BY {depositor}",
                                      sum(s.amount_kobo for s in batch), 0, "cash_deposit")
                line.sales.extend(batch)
                line.group_id = f"CD-{br.code}-{d:%Y%m%d}"
                for s in batch:
                    s.label, s.bank_line = "cash_deposited", line
            for s in pending[idx:]:
                s.label = "cash_not_yet_deposited"

    def _bank_other(self) -> None:
        cfg = self.cfg
        month_ends = [d for d in self._days() if (d + timedelta(days=1)).month != d.month]
        # Non-sales credits
        self._add_bank("ACC_A", datetime.combine(date(2026, 8, 18), time(10, 30), WAT),
                       "LOAN DISBURSEMENT - WORKING CAPITAL FACILITY", 250_000_000, 0, "non_sales_credit")
        for _ in range(3):
            d = self._pick_one(self._days()[1:-1])
            acc = self._pick_one(("ACC_A", "ACC_B"))
            naira = self._ri(300, 2_400) * 50
            self._add_bank(acc, datetime.combine(d, time(self._ri(9, 16), self._ri(0, 59)), WAT),
                           f"REFUND FROM {self._pick_one(SUPPLIERS)}", naira * 100, 0, "non_sales_credit")
        for d in month_ends:
            for acc in ("ACC_A", "ACC_B"):
                when = datetime.combine(d, time(23, 0), WAT)
                self._add_bank(acc, when, f"INTEREST CREDIT {d:%b %Y}".upper(), self._ri(30_000, 180_000), 0,
                               "non_sales_credit")
                self._add_bank(acc, when + timedelta(minutes=30), f"ACCOUNT MAINTENANCE FEE {d:%b %Y}".upper(),
                               0, 100_000, "bank_charge")
                self._add_bank(acc, when + timedelta(minutes=31), "VAT ON MAINTENANCE FEE", 0, 7_500, "bank_charge")
                self._add_bank(acc, when + timedelta(minutes=45), f"SMS ALERT CHARGES {d:%b %Y}".upper(),
                               0, 0, "bank_charge", computed="sms")
        # Unexplained debits (deliberate)
        templates = ("CHG REF {r}", "DEBIT ADJ {r}", "MISC CHARGE {r}", "ACCOUNT MAINTENANCE FEE {m}")
        amounts = (250_000, 1_575_000, 107_500, 100_000)
        early_days = [d for d in self._days() if d <= self.injection_cutoff]
        for i in range(cfg.n_unexplained_debits):
            d = self._pick_one(early_days)
            acc = self._pick_one(("ACC_A", "ACC_B"))
            narr = templates[i % 4].format(r=self._ri(100000, 999999), m=f"{d:%b %Y}".upper())
            self._add_bank(acc, datetime.combine(d, time(self._ri(1, 5), self._ri(0, 59)), WAT), narr, 0,
                           amounts[i % 4], "unexplained_debit")
        # Salaries (28th, or previous business day) and weekly supplier payments
        for d in month_ends:
            pay = date(d.year, d.month, 28)
            while not self.is_business_day(pay):
                pay -= timedelta(days=1)
            for acc in ("ACC_A", "ACC_B"):
                self._add_bank(acc, datetime.combine(pay, time(10, 0), WAT), f"SALARY PAYMENT {pay:%b %Y}".upper(),
                               0, 0, "salary_payment", computed="salary")
        for d in self._days():
            if d.weekday() == 0 and d != cfg.start_date:
                for acc in ("ACC_A", "ACC_B"):
                    self._add_bank(acc, datetime.combine(d, time(14, 0), WAT),
                                   f"TRF TO {self._pick_one(SUPPLIERS)} INV {self._ri(10000, 99999)}",
                                   0, 0, "supplier_payment", computed="supplier")

    def _bank_levies(self) -> None:
        """Daily-aggregated levy: NGN 50 per qualifying electronic credit >= NGN 10,000.

        This is a SAMPLE assumption of this simulated bank, configured here for
        realism; it is not asserted as a current statutory rule.
        """
        electronic = {"pos_settlement_single", "pos_settlement_batch", "customer_transfer",
                      "unrecorded_customer_transfer", "duplicate_settlement_credit", "non_sales_credit"}
        counts: Counter[tuple[str, date]] = Counter()
        for line in self.bank:
            if line.origin in electronic and line.credit_kobo >= 1_000_000 and not line.narration.startswith(
                    ("INTEREST", "LOAN")):
                counts[(line.account_key, line.posted_at.astimezone(WAT).date())] += 1
        for (acc, d), n in sorted(counts.items()):
            nxt = d + timedelta(days=1)
            if nxt > self.cfg.end_date:
                continue
            self._add_bank(acc, datetime.combine(nxt, time(7, 0), WAT),
                           f"ELECTRONIC MONEY TRANSFER LEVY {d:%d/%m/%Y}", 0, n * 5_000, "bank_charge_levy")

    def _balance_pass(self) -> None:
        """Order lines, compute computed debits, running balances and refs."""
        floor = 30_000_000  # keep at least NGN 300,000 before discretionary payments
        for acc_key, acc in ACCOUNTS.items():
            lines = sorted((b for b in self.bank if b.account_key == acc_key), key=lambda b: (b.posted_at, b.seq))
            balance = acc.opening_balance_kobo
            month_lines: Counter[tuple[int, int]] = Counter()
            recent_credits: list[tuple[datetime, int]] = []
            ref_seq = 0
            for line in lines:
                when = line.posted_at.astimezone(WAT)
                if line.computed == "supplier":
                    window_start = line.posted_at - timedelta(days=7)
                    inflow = sum(a for t, a in recent_credits if t >= window_start)
                    amount = (int(inflow * 0.6) // 100_000) * 100_000
                    amount = min(amount, max(balance - floor, 0) // 100_000 * 100_000)
                    if amount < 1_000_000:
                        line.dropped = True
                        continue
                    line.debit_kobo = amount
                elif line.computed == "salary":
                    if balance - acc.monthly_salary_kobo < 0:
                        log.warning("salary skipped: insufficient simulated balance",
                                    extra={"ctx": {"account": acc_key, "date": str(when.date())}})
                        line.dropped = True
                        continue
                    line.debit_kobo = acc.monthly_salary_kobo
                elif line.computed == "sms":
                    line.debit_kobo = 400 * (month_lines[(when.year, when.month)] + 1)  # NGN 4 per alert
                balance += line.credit_kobo - line.debit_kobo
                line.balance_kobo = balance
                month_lines[(when.year, when.month)] += 1
                if line.credit_kobo:
                    recent_credits.append((line.posted_at, line.credit_kobo))
                ref_seq += 1
                line.bank_ref = f"{acc.ref_prefix}{when:%y%m%d}{ref_seq:06d}"
        self.bank = [b for b in self.bank if not b.dropped]

    # -------------------------------------------------------------- run all
    def build(self) -> None:
        self._generate_base_sales()
        used = self._inject_sale_level_scenarios()
        self._assign_sale_ids()
        self._generate_pos()
        self._inject_pos_scenarios(used)
        self._settle_pos()
        self._bank_from_pos()
        self._bank_from_transfers(used)
        self._bank_cash_deposits()
        self._bank_other()
        self._bank_levies()
        self._balance_pass()
        self._finalise_sale_labels()

    def _finalise_sale_labels(self) -> None:
        by_sale = {t.sale.uid: t for t in self.pos if t.sale is not None and t.origin == "sale_payment"}
        for s in self.sales:
            if s.method != "POS" or s.duplicate_of is not None:
                continue
            t = by_sale[s.uid]
            s.label = {
                "settled_credited": "pos_settled_credited",
                "settled_credit_missing": "pos_settled_credit_missing",
                "approved_overdue": "pos_unsettled_overdue",
                "approved_pending_within_window": "pos_pending_within_window",
                "reversed": "pos_reversed_but_recorded",
            }[t.settlement_truth]

    # ------------------------------------------------------------- writing
    def write(self, output_dir: Path) -> GenerationResult:
        output_dir.mkdir(parents=True, exist_ok=True)
        gt_dir = output_dir / "ground_truth"
        gt_dir.mkdir(exist_ok=True)
        files: dict[str, Path] = {}

        # --- store_sales.csv
        sales_rows = [[
            s.sale_id, _fmt_ts(s.sale_ts), s.branch.name, s.cashier_id, s.method, _money(s.amount_kobo),
            s.reference_note, s.payment_reference,
            s.terminal.terminal_id if (s.terminal is not None and s.show_terminal) else "",
        ] for s in self.sales]
        files["store_sales"] = output_dir / "store_sales.csv"
        _write_csv(files["store_sales"], SALES_COLUMNS, sales_rows)

        # --- pos_logs.csv (duplicate export rows placed right after originals)
        pos_sorted = sorted(self.pos, key=lambda t: (t.txn_time, t.rrn))
        pos_rows: list[list[str]] = []
        pos_row_of: dict[int, int] = {}
        dup_rows: list[tuple[int, int, PosTxn]] = []  # (dup_row, original_row, txn)
        for t in pos_sorted:
            spec = SAMPLE_PROVIDERS[t.terminal.provider]
            off = spec.export_utc_offset_hours
            row = [t.transaction_id, t.terminal.terminal_id, t.rrn, _fmt_ts(t.txn_time, off),
                   _fmt_ts(t.settlement_time, off) if t.settlement_time else "",
                   _money(t.gross_kobo), _money(t.fee_kobo), _money(t.net_kobo),
                   spec.status_labels[t.status], spec.code]
            pos_rows.append(row)
            pos_row_of[t.uid] = len(pos_rows)
            if t.duplicate_row:
                pos_rows.append(list(row))
                dup_rows.append((len(pos_rows), pos_row_of[t.uid], t))
        files["pos_logs"] = output_dir / "pos_logs.csv"
        _write_csv(files["pos_logs"], POS_COLUMNS, pos_rows)

        # --- bank_statement.csv (account A then B, chronological)
        bank_sorted = sorted(self.bank, key=lambda b: (b.account_key, b.posted_at, b.seq))
        bank_row_of: dict[int, int] = {}
        bank_rows = []
        for i, b in enumerate(bank_sorted, start=1):
            acc = ACCOUNTS[b.account_key]
            bank_rows.append([b.bank_ref, f"{b.posted_at.astimezone(WAT).date():%Y-%m-%d}", b.narration,
                              _money(b.credit_kobo) if b.credit_kobo else "",
                              _money(b.debit_kobo) if b.debit_kobo else "",
                              _money(b.balance_kobo), acc.bank_name, acc.masked_identifier])
            bank_row_of[b.seq] = i
        files["bank_statement"] = output_dir / "bank_statement.csv"
        _write_csv(files["bank_statement"], BANK_COLUMNS, bank_rows)

        # --- ground truth
        files.update(self._write_ground_truth(gt_dir, pos_sorted, pos_row_of, dup_rows, bank_sorted, bank_row_of))

        summary = self._summary(files, pos_rows, bank_sorted)
        files["summary_json"] = output_dir / "generation_summary.json"
        files["summary_json"].write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        files["summary_md"] = output_dir / "generation_summary.md"
        files["summary_md"].write_text(self._summary_markdown(summary), encoding="utf-8")
        return GenerationResult(output_dir, files, summary)

    def _write_ground_truth(self, gt_dir: Path, pos_sorted: list[PosTxn], pos_row_of: dict[int, int],
                            dup_rows: list[tuple[int, int, PosTxn]], bank_sorted: list[BankLine],
                            bank_row_of: dict[int, int]) -> dict[str, Path]:
        files: dict[str, Path] = {}
        sale_pos: dict[int, PosTxn] = {t.sale.uid: t for t in self.pos if t.sale is not None}

        # links.csv
        links: list[list[Any]] = []

        def add_link(kind: str, sale: Sale | None, pos: PosTxn | None, bank: BankLine | None, group: str = "") -> None:
            links.append([f"L{len(links) + 1:06d}", kind, sale.sale_id if sale else "",
                          pos_row_of[pos.uid] if pos else "", pos.rrn if pos else "",
                          bank_row_of[bank.seq] if bank else "", bank.bank_ref if bank else "", group])

        for s in self.sales:
            t = sale_pos.get(s.uid)
            if t is not None:
                add_link("sale_pos", s, t, None)
        for t in pos_sorted:
            if t.bank_line is not None:
                kind = "pos_bank_batch" if t.bank_line.origin == "pos_settlement_batch" else "pos_bank_single"
                add_link(kind, None, t, t.bank_line, t.bank_line.group_id)
        for s in self.sales:
            if s.bank_line is not None:
                kind = "cash_deposit" if s.method == "Cash" else "sale_bank_transfer"
                add_link(kind, s, None, s.bank_line, s.bank_line.group_id)
        files["gt_links"] = gt_dir / "links.csv"
        _write_csv(files["gt_links"], ["link_id", "link_type", "sale_id", "pos_row", "pos_rrn", "bank_row",
                                       "bank_ref", "group_id"], links)

        # labels
        files["gt_sales_labels"] = gt_dir / "sales_labels.csv"
        _write_csv(files["gt_sales_labels"], ["sale_id", "payment_method", "true_label"],
                   [[s.sale_id, s.method, s.label] for s in self.sales])
        pos_label_rows: list[list[Any]] = []
        dup_by_orig = {orig: dup for dup, orig, _ in dup_rows}
        for t in pos_sorted:
            row = pos_row_of[t.uid]
            pos_label_rows.append([row, t.rrn, t.origin, t.settlement_truth, t.fee_anomaly_kind or "",
                                   t.sale.sale_id if t.sale else ""])
            if row in dup_by_orig:
                pos_label_rows.append([dup_by_orig[row], t.rrn, "duplicate_export_row", t.settlement_truth,
                                       t.fee_anomaly_kind or "", t.sale.sale_id if t.sale else ""])
        files["gt_pos_labels"] = gt_dir / "pos_labels.csv"
        _write_csv(files["gt_pos_labels"], ["pos_row", "rrn", "origin", "settlement_truth", "fee_anomaly_kind",
                                            "sale_id"], pos_label_rows)
        files["gt_bank_labels"] = gt_dir / "bank_labels.csv"
        _write_csv(files["gt_bank_labels"], ["bank_row", "bank_ref", "account_key", "true_origin"],
                   [[bank_row_of[b.seq], b.bank_ref, b.account_key, b.origin] for b in bank_sorted])

        # anomalies.csv (and non-anomaly controls)
        anomalies: list[list[Any]] = []

        def add(category: str, classification: str, source: str, amount: int, desc: str, *, sale: Sale | None = None,
                pos_row: int | str = "", bank: BankLine | None = None, related: str = "") -> None:
            anomalies.append([f"A{len(anomalies) + 1:04d}", category, classification, source,
                              sale.sale_id if sale else "", pos_row, bank_row_of[bank.seq] if bank else "",
                              related, kobo_to_naira_str(amount), desc])

        for s in self.sales:
            if s.injection == "unverified_transfer":
                add("UNVERIFIED_TRANSFER", "anomaly", "sales", s.amount_kobo,
                    "Transfer sale with no corresponding bank credit", sale=s)
            elif s.injection == "transfer_amount_mismatch":
                assert s.bank_line is not None
                diff = s.bank_line.credit_kobo - s.amount_kobo
                add("TRANSFER_AMOUNT_MISMATCH", "anomaly", "sales", abs(diff),
                    f"Bank credit differs from recorded sale by {kobo_to_naira_str(diff)}", sale=s, bank=s.bank_line)
            elif s.injection == "duplicate_sale_entry":
                assert s.duplicate_of is not None
                add("DUPLICATE_CANDIDATE", "anomaly", "sales", s.amount_kobo,
                    "Sale keyed twice; this entry has no payment counterpart", sale=s,
                    related=s.duplicate_of.sale_id)
            elif s.twin_of is not None:
                add("LEGITIMATE_NEAR_DUPLICATE", "not_anomaly", "sales", s.amount_kobo,
                    "Distinct customer, same amount and terminal within 90s; both genuinely paid", sale=s,
                    related=s.twin_of.sale_id)
        for t in pos_sorted:
            row = pos_row_of[t.uid]
            if t.settlement_truth == "approved_overdue":
                add("UNSETTLED_POS", "anomaly", "pos", t.gross_kobo,
                    "Approved POS transaction never settled after the settlement window", sale=t.sale, pos_row=row)
            elif t.settlement_truth == "settled_credit_missing":
                add("MISSING_SETTLEMENT_CREDIT", "anomaly", "pos", t.net_kobo or 0,
                    "Provider reports settled but no bank credit includes it", sale=t.sale, pos_row=row)
            elif t.settlement_truth == "reversed":
                add("REVERSED_BUT_RECORDED", "anomaly", "pos", t.gross_kobo,
                    "POS payment reversed but sale still recorded as paid", sale=t.sale, pos_row=row)
            elif t.settlement_truth == "approved_pending_within_window":
                add("PENDING_WITHIN_WINDOW", "not_anomaly", "pos", t.gross_kobo,
                    "Approved; settlement is expected after the statement period", sale=t.sale, pos_row=row)
            if t.fee_anomaly_kind:
                expected = SAMPLE_PROVIDERS[t.terminal.provider].fee_schedule.fee_for(t.gross_kobo)
                add("FEE_ANOMALY", "anomaly", "pos", (t.fee_kobo or 0) - expected,
                    f"{t.fee_anomaly_kind}: fee {kobo_to_naira_str(t.fee_kobo or 0)} vs expected "
                    f"{kobo_to_naira_str(expected)}", sale=t.sale, pos_row=row, bank=t.bank_line)
            if t.injection == "delayed_settlement":
                add("DELAYED_SETTLEMENT", "not_anomaly", "pos", t.net_kobo or 0,
                    "Settled 2-5 days later than usual; informational", sale=t.sale, pos_row=row, bank=t.bank_line)
        for dup_row, orig_row, t in dup_rows:
            add("DUPLICATE_CANDIDATE", "anomaly", "pos", t.gross_kobo,
                "POS export contains the same transaction row twice", sale=t.sale, pos_row=dup_row,
                related=f"pos_row:{orig_row}")
        for b in bank_sorted:
            if b.origin == "duplicate_settlement_credit":
                assert b.duplicate_of is not None
                add("DUPLICATE_CANDIDATE", "anomaly", "bank", b.credit_kobo,
                    "Settlement credited twice", bank=b, related=f"bank_row:{bank_row_of[b.duplicate_of.seq]}")
            elif b.origin == "unrecorded_customer_transfer":
                add("UNEXPLAINED_BANK_CREDIT", "anomaly", "bank", b.credit_kobo,
                    "Customer transfer with no recorded sale", bank=b)
            elif b.origin == "unexplained_debit":
                add("UNEXPLAINED_BANK_DEBIT", "anomaly", "bank", b.debit_kobo,
                    "Debit not attributable to a known charge or payment", bank=b)
        files["gt_anomalies"] = gt_dir / "anomalies.csv"
        _write_csv(files["gt_anomalies"], ["anomaly_id", "category", "expected_classification", "source", "sale_id",
                                           "pos_row", "bank_row", "related", "amount_ngn", "description"], anomalies)
        self._anomaly_rows = anomalies
        return files

    def _summary(self, files: dict[str, Path], pos_rows: list[list[str]], bank_sorted: list[BankLine]) -> dict:
        cfg = self.cfg
        by_cat: dict[str, dict[str, Any]] = {}
        for row in self._anomaly_rows:
            cat, cls, amount = row[1], row[2], row[8]
            entry = by_cat.setdefault(cat, {"expected_classification": cls, "count": 0, "amount_kobo": 0})
            entry["count"] += 1
            entry["amount_kobo"] += int(Decimal(amount) * 100)
        for entry in by_cat.values():
            entry["amount_ngn"] = kobo_to_naira_str(entry.pop("amount_kobo"))
        sales_total = Counter()
        for s in self.sales:
            sales_total[s.method] += s.amount_kobo
        return {
            "generator_version": GENERATOR_VERSION,
            "seed": cfg.seed,
            "period": {"start": cfg.start_date.isoformat(), "end": cfg.end_date.isoformat(),
                       "days": (cfg.end_date - cfg.start_date).days + 1, "timezone": "Africa/Lagos (UTC+01:00)"},
            "disclaimer": "Synthetic data. Business, providers, banks and people are fictional.",
            "records": {"store_sales": len(self.sales), "pos_logs": len(pos_rows), "bank_statement": len(bank_sorted)},
            "sales_by_method": dict(sorted(Counter(s.method for s in self.sales).items())),
            "sales_value_by_method_ngn": {k: kobo_to_naira_str(v) for k, v in sorted(sales_total.items())},
            "sales_by_branch": dict(sorted(Counter(s.branch.name for s in self.sales).items())),
            "cashiers": len({s.cashier_id for s in self.sales}),
            "terminals": len(self.terminals),
            "pos_rows_by_provider": dict(sorted(Counter(r[9] for r in pos_rows).items())),
            "pos_internal_status": dict(sorted(Counter(t.status for t in self.pos).items())),
            "bank_lines_by_origin": dict(sorted(Counter(b.origin for b in bank_sorted).items())),
            "batch_settlements": sum(1 for b in bank_sorted if b.origin == "pos_settlement_batch"),
            "scenarios": dict(sorted(by_cat.items())),
            "file_sha256": {k: _sha256(p) for k, p in sorted(files.items())},
        }

    @staticmethod
    def _summary_markdown(summary: dict) -> str:
        lines = [
            "# NairaFlow Recon — Sample Data Generation Summary", "",
            f"*{summary['disclaimer']}*", "",
            f"- Generator version: `{summary['generator_version']}`  ",
            f"- Seed: `{summary['seed']}`  ",
            f"- Period: {summary['period']['start']} to {summary['period']['end']} "
            f"({summary['period']['days']} days, {summary['period']['timezone']})", "",
            "## Records", "", "| File | Rows |", "|---|---:|",
        ]
        lines += [f"| {k} | {v:,} |" for k, v in summary["records"].items()]
        lines += ["", "## Sales by payment method", "", "| Method | Count | Value (NGN) |", "|---|---:|---:|"]
        lines += [f"| {m} | {c:,} | {summary['sales_value_by_method_ngn'][m]} |"
                  for m, c in summary["sales_by_method"].items()]
        lines += ["", "## Bank lines by true origin", "", "| Origin | Lines |", "|---|---:|"]
        lines += [f"| {k} | {v:,} |" for k, v in summary["bank_lines_by_origin"].items()]
        lines += ["", "## Deliberately introduced scenarios", "",
                  "`not_anomaly` rows are controls: realistic situations the engine must NOT flag.", "",
                  "| Category | Expected classification | Count | Amount (NGN) |", "|---|---|---:|---:|"]
        lines += [f"| {k} | {v['expected_classification']} | {v['count']} | {v['amount_ngn']} |"
                  for k, v in summary["scenarios"].items()]
        lines += ["", "Amount meaning per category is defined in docs/10_TESTING_AND_VALIDATION.md.", ""]
        return "\n".join(lines)


def generate(config: GeneratorConfig, output_dir: Path) -> GenerationResult:
    """Build the simulated world and write all files. Pure function of config."""
    gen = SampleDataGenerator(config)
    gen.build()
    result = gen.write(output_dir)
    log.info("sample data generated", extra={"ctx": {"seed": config.seed, "output_dir": str(output_dir),
                                                     **result.summary["records"]}})
    return result


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate deterministic NairaFlow Recon sample data.")
    p.add_argument("--seed", type=int, default=GeneratorConfig.seed)
    p.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "generated")
    p.add_argument("--start", type=date.fromisoformat, default=GeneratorConfig.start_date)
    p.add_argument("--end", type=date.fromisoformat, default=GeneratorConfig.end_date)
    p.add_argument("--daily-sales-per-branch", type=float, default=GeneratorConfig.base_daily_sales_per_branch)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    configure_logging(args.log_level)
    cfg = GeneratorConfig(seed=args.seed, start_date=args.start, end_date=args.end,
                          base_daily_sales_per_branch=args.daily_sales_per_branch)
    result = generate(cfg, args.output_dir)
    print(f"Wrote sample data to {result.output_dir}")
    for name, count in result.summary["records"].items():
        print(f"  {name:<15} {count:>6,} rows")
    print(f"  summary         {result.files['summary_md']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
