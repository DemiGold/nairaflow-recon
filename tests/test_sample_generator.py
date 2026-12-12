"""Verification of the deterministic sample-data generator (Phase 1, Task 4).

These tests check the generated files *from the outside*: they parse the CSVs
a merchant would upload, re-derive expected values independently (using the
merchant configuration in config/providers.toml rather than the generator's
internal constants), and confirm every injected scenario is really present.
"""

from __future__ import annotations

import hashlib
import re
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from data.sample_generator import (
    BANK_COLUMNS, POS_COLUMNS, SALES_COLUMNS, SAMPLE_PROVIDERS, GeneratorConfig, generate,
)
from tests.conftest import SampleData
from utils.config import PROJECT_ROOT, load_business_rules, load_providers
from utils.money import naira_to_kobo

AMOUNT_RE = re.compile(r"^\d+\.\d{2}$")
PROVIDERS = load_providers()


def kobo(text: str) -> int:
    return naira_to_kobo(text)


def internal_status(row) -> str:
    return PROVIDERS[row["payment_provider"]].to_internal_status(row["status"])


def ts(text: str) -> datetime:
    dt = datetime.fromisoformat(text)
    assert dt.tzinfo is not None, f"timestamp without UTC offset: {text}"
    return dt


def links_of(sample: SampleData, kind: str):
    return sample.links[sample.links["link_type"] == kind]


def anomalies_of(sample: SampleData, category: str):
    return sample.anomalies[sample.anomalies["category"] == category]


# --------------------------------------------------------------------------- files & schemas
def test_all_output_files_created(sample: SampleData) -> None:
    out = sample.result.output_dir
    expected = ["store_sales.csv", "pos_logs.csv", "bank_statement.csv", "generation_summary.json",
                "generation_summary.md", "ground_truth/links.csv", "ground_truth/anomalies.csv",
                "ground_truth/sales_labels.csv", "ground_truth/pos_labels.csv", "ground_truth/bank_labels.csv"]
    for rel in expected:
        assert (out / rel).is_file(), rel
        assert (out / rel).stat().st_size > 0, rel


def test_business_file_schemas(sample: SampleData) -> None:
    assert list(sample.sales.columns) == SALES_COLUMNS
    assert list(sample.pos.columns)[1:] == POS_COLUMNS
    assert list(sample.bank.columns)[1:] == BANK_COLUMNS


def test_ground_truth_is_separate_from_business_files(sample: SampleData) -> None:
    leaked = {"true_label", "true_origin", "settlement_truth", "expected_classification", "link_type"}
    for df in (sample.sales, sample.pos, sample.bank):
        assert not leaked & set(df.columns)
    out = sample.result.output_dir
    assert sorted(p.name for p in out.glob("*.csv")) == ["bank_statement.csv", "pos_logs.csv", "store_sales.csv"]


def test_production_code_never_references_ground_truth() -> None:
    """Static guard: the engine must not be able to read ground-truth labels."""
    offenders = []
    for folder in ("etl", "engine", "services"):
        for py in (PROJECT_ROOT / folder).rglob("*.py"):
            if "ground_truth" in py.read_text(encoding="utf-8"):
                offenders.append(str(py))
    if "ground_truth" in (PROJECT_ROOT / "app.py").read_text(encoding="utf-8"):
        offenders.append("app.py")
    assert offenders == []


# --------------------------------------------------------------------------- volume & diversity
def test_minimum_volume_and_diversity(sample: SampleData) -> None:
    s = sample.sales
    assert len(s) >= 2000
    assert s["branch_name"].nunique() >= 4
    assert s["cashier_id"].nunique() >= 8
    assert set(s["payment_method"]) == {"POS", "Transfer", "Cash"}
    assert sample.pos["terminal_id"].nunique() >= 8
    assert set(sample.pos["payment_provider"]) == set(SAMPLE_PROVIDERS)
    assert sample.bank["account_identifier"].nunique() == 2


def test_account_identifiers_are_masked(sample: SampleData) -> None:
    assert sample.bank["account_identifier"].str.fullmatch(r"\*{6}\d{4}").all()


# --------------------------------------------------------------------------- amounts
def test_amount_formats_are_exact_two_decimal(sample: SampleData) -> None:
    assert sample.sales["expected_amount_ngn"].str.fullmatch(AMOUNT_RE).all()
    assert (sample.sales["expected_amount_ngn"].map(kobo) > 0).all()
    for col in ("gross_amount_ngn", "fee_deducted_ngn", "net_settled_ngn"):
        vals = sample.pos[col][sample.pos[col] != ""]
        assert vals.str.fullmatch(AMOUNT_RE).all(), col
    assert (sample.pos["gross_amount_ngn"].map(kobo) > 0).all()
    for col in ("credit_amount_ngn", "debit_amount_ngn", "balance_ngn"):
        vals = sample.bank[col][sample.bank[col] != ""]
        assert vals.str.fullmatch(AMOUNT_RE).all(), col


def test_pos_settled_rows_net_equals_gross_minus_fee(sample: SampleData) -> None:
    for _, r in sample.pos.iterrows():
        if internal_status(r) == "SETTLED":
            assert kobo(r["net_settled_ngn"]) == kobo(r["gross_amount_ngn"]) - kobo(r["fee_deducted_ngn"])
            assert 0 < kobo(r["fee_deducted_ngn"]) < kobo(r["gross_amount_ngn"])


def test_fees_match_merchant_config_except_injected_anomalies(sample: SampleData) -> None:
    """Fee expectation is computed from config/providers.toml, independently of the generator."""
    anomalous_rows = set(anomalies_of(sample, "FEE_ANOMALY")["pos_row"].astype(int))
    mismatched = set()
    for _, r in sample.pos.iterrows():
        if internal_status(r) != "SETTLED":
            continue
        expected = PROVIDERS[r["payment_provider"]].fee_schedule.fee_for(kobo(r["gross_amount_ngn"]))
        if kobo(r["fee_deducted_ngn"]) != expected:
            mismatched.add(int(r["source_row"]))
    # duplicate export rows of a fee-anomaly transaction would also mismatch
    dup_rows = {int(x) for x in sample.pos_labels.query("origin == 'duplicate_export_row'")["pos_row"]}
    assert mismatched - dup_rows == anomalous_rows
    assert len(anomalous_rows) == sample.config.n_fee_anomalies


def test_status_field_consistency(sample: SampleData) -> None:
    for _, r in sample.pos.iterrows():
        status = internal_status(r)
        if status == "SETTLED":
            assert r["settlement_time"] and r["fee_deducted_ngn"] and r["net_settled_ngn"]
            assert ts(r["settlement_time"]) >= ts(r["transaction_time"])
        else:
            assert r["settlement_time"] == r["fee_deducted_ngn"] == r["net_settled_ngn"] == ""


def test_bank_lines_are_credit_xor_debit_and_balances_reconcile(sample: SampleData) -> None:
    b = sample.bank
    assert ((b["credit_amount_ngn"] == "") ^ (b["debit_amount_ngn"] == "")).all()
    for _, grp in b.groupby("account_identifier", sort=False):
        prev = None
        for _, r in grp.iterrows():
            delta = (kobo(r["credit_amount_ngn"]) if r["credit_amount_ngn"] else 0) - \
                    (kobo(r["debit_amount_ngn"]) if r["debit_amount_ngn"] else 0)
            if prev is not None:
                assert kobo(r["balance_ngn"]) == prev + delta, r["bank_ref"]
            prev = kobo(r["balance_ngn"])
        assert (grp["value_date"].tolist() == sorted(grp["value_date"].tolist()))
    assert (b["balance_ngn"].map(kobo) >= 0).all()


# --------------------------------------------------------------------------- timestamps & identifiers
def test_timestamps_are_valid_and_inside_period(sample: SampleData) -> None:
    cfg = sample.config
    lo = datetime.fromisoformat(f"{cfg.start_date}T00:00:00+01:00")
    hi = datetime.fromisoformat(f"{cfg.end_date}T23:59:59+01:00") + timedelta(hours=1)
    for t in sample.sales["transaction_timestamp"]:
        assert lo <= ts(t) <= hi
        assert t.endswith("+01:00")
    for _, r in sample.pos.iterrows():
        assert lo - timedelta(minutes=5) <= ts(r["transaction_time"]) <= hi
        offset = "+00:00" if r["payment_provider"] == "HARMATTANPAY" else "+01:00"
        assert r["transaction_time"].endswith(offset)
        if r["settlement_time"]:
            assert ts(r["settlement_time"]) <= hi
    for d in sample.bank["value_date"]:
        assert cfg.start_date <= date.fromisoformat(d) <= cfg.end_date


def test_identifier_uniqueness(sample: SampleData) -> None:
    assert sample.sales["sale_id"].is_unique
    assert sample.bank["bank_ref"].is_unique
    dup_rows = set(sample.pos_labels.query("origin == 'duplicate_export_row'")["pos_row"].astype(int))
    originals = sample.pos[~sample.pos["source_row"].isin(dup_rows)]
    assert originals["rrn"].is_unique
    assert sample.pos["rrn"].str.fullmatch(r"\d{12}").all()  # text, leading zeros preserved


def test_every_record_has_a_ground_truth_label(sample: SampleData) -> None:
    assert len(sample.sales_labels) == len(sample.sales)
    assert (sample.sales_labels["true_label"] != "").all()
    assert sorted(sample.pos_labels["pos_row"].astype(int)) == list(range(1, len(sample.pos) + 1))
    assert sorted(sample.bank_labels["bank_row"].astype(int)) == list(range(1, len(sample.bank) + 1))


# --------------------------------------------------------------------------- relationships
def test_links_reference_existing_records(sample: SampleData) -> None:
    sale_ids = set(sample.sales["sale_id"])
    pos_by_row = sample.pos.set_index("source_row")
    bank_by_row = sample.bank.set_index("source_row")
    for _, l in sample.links.iterrows():
        if l["sale_id"]:
            assert l["sale_id"] in sale_ids
        if l["pos_row"]:
            assert pos_by_row.loc[int(l["pos_row"]), "rrn"] == l["pos_rrn"]
        if l["bank_row"]:
            assert bank_by_row.loc[int(l["bank_row"]), "bank_ref"] == l["bank_ref"]


def test_sale_to_pos_links_have_equal_amounts(sample: SampleData) -> None:
    sales = sample.sales.set_index("sale_id")
    pos = sample.pos.set_index("source_row")
    for _, l in links_of(sample, "sale_pos").iterrows():
        assert sales.loc[l["sale_id"], "payment_method"] == "POS"
        assert kobo(sales.loc[l["sale_id"], "expected_amount_ngn"]) == kobo(pos.loc[int(l["pos_row"]), "gross_amount_ngn"])


def test_single_settlements_equal_net(sample: SampleData) -> None:
    pos = sample.pos.set_index("source_row")
    bank = sample.bank.set_index("source_row")
    for _, l in links_of(sample, "pos_bank_single").iterrows():
        assert kobo(bank.loc[int(l["bank_row"]), "credit_amount_ngn"]) == kobo(pos.loc[int(l["pos_row"]), "net_settled_ngn"])


def test_batch_settlements_equal_sum_of_member_nets(sample: SampleData) -> None:
    pos = sample.pos.set_index("source_row")
    bank = sample.bank.set_index("source_row")
    batch = links_of(sample, "pos_bank_batch")
    assert batch["group_id"].nunique() > 50
    multi = 0
    for (_, bank_row), grp in batch.groupby(["group_id", "bank_row"]):
        nets = sum(kobo(pos.loc[int(r), "net_settled_ngn"]) for r in grp["pos_row"])
        assert kobo(bank.loc[int(bank_row), "credit_amount_ngn"]) == nets
        multi += len(grp) > 1
    assert multi > 50, "expected many genuinely multi-transaction batches"


def test_transfer_links_amounts(sample: SampleData) -> None:
    sales = sample.sales.set_index("sale_id")
    bank = sample.bank.set_index("source_row")
    mismatch = set(anomalies_of(sample, "TRANSFER_AMOUNT_MISMATCH")["sale_id"])
    for _, l in links_of(sample, "sale_bank_transfer").iterrows():
        sale_amt = kobo(sales.loc[l["sale_id"], "expected_amount_ngn"])
        credit = kobo(bank.loc[int(l["bank_row"]), "credit_amount_ngn"])
        assert sales.loc[l["sale_id"], "payment_method"] == "Transfer"
        assert (credit != sale_amt) == (l["sale_id"] in mismatch)


def test_cash_deposits_sum_cash_sales_and_cash_never_expected_electronically(sample: SampleData) -> None:
    sales = sample.sales.set_index("sale_id")
    bank = sample.bank.set_index("source_row")
    for bank_row, grp in links_of(sample, "cash_deposit").groupby("bank_row"):
        assert all(sales.loc[sid, "payment_method"] == "Cash" for sid in grp["sale_id"])
        total = sum(kobo(sales.loc[sid, "expected_amount_ngn"]) for sid in grp["sale_id"])
        assert kobo(bank.loc[int(bank_row), "credit_amount_ngn"]) == total
        assert bank.loc[int(bank_row), "narration"].startswith("CASH DEPOSIT")
    cash_ids = set(sample.sales.query("payment_method == 'Cash'")["sale_id"])
    electronic = sample.links[sample.links["link_type"].isin(["sale_pos", "sale_bank_transfer"])]
    assert not cash_ids & set(electronic["sale_id"])


def test_batched_providers_do_not_put_rrns_in_narration(sample: SampleData) -> None:
    """Batch credits must be explainable only by aggregation (Stage 3), not by reference."""
    bank = sample.bank.set_index("source_row")
    for row in links_of(sample, "pos_bank_batch")["bank_row"].unique():
        assert "RRN" not in bank.loc[int(row), "narration"]


# --------------------------------------------------------------------------- injected scenarios
def test_injected_scenario_counts(sample: SampleData) -> None:
    c = sample.config
    counts = sample.anomalies["category"].value_counts().to_dict()
    assert counts["UNVERIFIED_TRANSFER"] == c.n_unverified_transfers
    assert counts["TRANSFER_AMOUNT_MISMATCH"] == c.n_transfer_amount_mismatches
    assert counts["UNEXPLAINED_BANK_CREDIT"] == c.n_unrecorded_transfers
    assert counts["UNSETTLED_POS"] == c.n_unsettled_pos
    assert counts["MISSING_SETTLEMENT_CREDIT"] == c.n_missing_settlement_credits
    assert counts["FEE_ANOMALY"] == c.n_fee_anomalies
    assert counts["REVERSED_BUT_RECORDED"] == c.n_reversed_but_recorded
    assert counts["DELAYED_SETTLEMENT"] == c.n_delayed_settlements
    assert counts["UNEXPLAINED_BANK_DEBIT"] == c.n_unexplained_debits
    assert counts["LEGITIMATE_NEAR_DUPLICATE"] == c.n_legitimate_near_duplicates
    assert counts["DUPLICATE_CANDIDATE"] == (c.n_duplicate_pos_rows + c.n_duplicate_sale_entries
                                             + c.n_duplicate_settlement_credits)
    assert counts.get("PENDING_WITHIN_WINDOW", 0) > 0


def test_unverified_transfers_have_no_bank_credit(sample: SampleData) -> None:
    linked = set(links_of(sample, "sale_bank_transfer")["sale_id"])
    for sid in anomalies_of(sample, "UNVERIFIED_TRANSFER")["sale_id"]:
        assert sample.sales.set_index("sale_id").loc[sid, "payment_method"] == "Transfer"
        assert sid not in linked


def test_unsettled_pos_are_approved_old_and_uncredited(sample: SampleData) -> None:
    pos = sample.pos.set_index("source_row")
    credited = set(sample.links.query("link_type in ['pos_bank_single','pos_bank_batch']")["pos_row"])
    cutoff = sample.config.end_date - timedelta(days=sample.config.injection_cutoff_days)
    for row in anomalies_of(sample, "UNSETTLED_POS")["pos_row"]:
        r = pos.loc[int(row)]
        assert internal_status(r) == "APPROVED" and r["settlement_time"] == ""
        assert ts(r["transaction_time"]).date() <= cutoff
        assert row not in credited


def test_pending_controls_are_recent(sample: SampleData) -> None:
    """Approved-but-unsettled at period end is a timing difference, NOT an anomaly."""
    pos = sample.pos.set_index("source_row")
    pending = sample.anomalies.query("category == 'PENDING_WITHIN_WINDOW'")
    assert (pending["expected_classification"] == "not_anomaly").all()
    for row in pending["pos_row"]:
        r = pos.loc[int(row)]
        assert internal_status(r) == "APPROVED"
        assert ts(r["transaction_time"]).date() >= sample.config.end_date - timedelta(days=4)


def test_missing_settlement_credits_are_settled_but_uncredited(sample: SampleData) -> None:
    pos = sample.pos.set_index("source_row")
    credited = set(sample.links.query("link_type in ['pos_bank_single','pos_bank_batch']")["pos_row"])
    for row in anomalies_of(sample, "MISSING_SETTLEMENT_CREDIT")["pos_row"]:
        assert internal_status(pos.loc[int(row)]) == "SETTLED"
        assert row not in credited


def test_reversed_but_recorded(sample: SampleData) -> None:
    pos = sample.pos.set_index("source_row")
    sale_ids = set(sample.sales["sale_id"])
    for _, a in anomalies_of(sample, "REVERSED_BUT_RECORDED").iterrows():
        assert internal_status(pos.loc[int(a["pos_row"])]) == "REVERSED"
        assert a["sale_id"] in sale_ids


def test_duplicate_candidates_manifest(sample: SampleData) -> None:
    pos = sample.pos.set_index("source_row")
    bank = sample.bank.set_index("source_row")
    sales = sample.sales.set_index("sale_id")
    linked_sales = set(sample.links["sale_id"])
    dups = anomalies_of(sample, "DUPLICATE_CANDIDATE")
    for _, a in dups[dups["source"] == "pos"].iterrows():
        orig = int(a["related"].split(":")[1])
        assert pos.loc[int(a["pos_row"]), POS_COLUMNS].tolist() == pos.loc[orig, POS_COLUMNS].tolist()
    for _, a in dups[dups["source"] == "sales"].iterrows():
        dup, orig = sales.loc[a["sale_id"]], sales.loc[a["related"]]
        assert (dup["branch_name"], dup["payment_method"], dup["expected_amount_ngn"]) == \
               (orig["branch_name"], orig["payment_method"], orig["expected_amount_ngn"])
        gap = ts(dup["transaction_timestamp"]) - ts(orig["transaction_timestamp"])
        assert timedelta(0) < gap <= timedelta(minutes=5)
        assert a["sale_id"] not in linked_sales
    for _, a in dups[dups["source"] == "bank"].iterrows():
        orig = int(a["related"].split(":")[1])
        d, o = bank.loc[int(a["bank_row"])], bank.loc[orig]
        assert (d["narration"], d["credit_amount_ngn"]) == (o["narration"], o["credit_amount_ngn"])
        assert a["bank_row"] not in set(sample.links["bank_row"])


def test_legitimate_near_duplicates_are_distinct_paid_transactions(sample: SampleData) -> None:
    sale_pos = links_of(sample, "sale_pos").set_index("sale_id")
    pos = sample.pos.set_index("source_row")
    for _, a in anomalies_of(sample, "LEGITIMATE_NEAR_DUPLICATE").iterrows():
        assert a["expected_classification"] == "not_anomaly"
        r1, r2 = pos.loc[int(sale_pos.loc[a["sale_id"], "pos_row"])], pos.loc[int(sale_pos.loc[a["related"], "pos_row"])]
        assert r1["rrn"] != r2["rrn"]
        assert r1["terminal_id"] == r2["terminal_id"] and r1["gross_amount_ngn"] == r2["gross_amount_ngn"]
        assert abs(ts(r1["transaction_time"]) - ts(r2["transaction_time"])) <= timedelta(seconds=90)


def test_unexplained_bank_lines_are_unlinked(sample: SampleData) -> None:
    linked = set(sample.links["bank_row"])
    for cat in ("UNEXPLAINED_BANK_CREDIT", "UNEXPLAINED_BANK_DEBIT"):
        for row in anomalies_of(sample, cat)["bank_row"]:
            assert row not in linked


def test_summary_matches_files(sample: SampleData) -> None:
    rec = sample.result.summary["records"]
    assert rec == {"store_sales": len(sample.sales), "pos_logs": len(sample.pos), "bank_statement": len(sample.bank)}


# --------------------------------------------------------------------------- configuration agreement
def test_merchant_config_agrees_with_generator_world() -> None:
    assert set(PROVIDERS) == set(SAMPLE_PROVIDERS)
    for code, spec in SAMPLE_PROVIDERS.items():
        cfg = PROVIDERS[code]
        assert cfg.fee_schedule == spec.fee_schedule, code
        assert cfg.settlement_mode == spec.settlement_mode
        assert cfg.settlement_lag_business_days == spec.settlement_lag_business_days
        assert cfg.settlement_account == spec.account_key
        assert {native: internal for internal, native in spec.status_labels.items()} == cfg.status_map
    rules = load_business_rules()
    assert [date.fromisoformat(d) for d in rules["calendar"]["public_holidays"]] == list(GeneratorConfig().public_holidays)


# --------------------------------------------------------------------------- reproducibility
def _hashes(folder: Path) -> dict[str, str]:
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


@pytest.mark.slow
def test_same_seed_is_byte_identical(sample: SampleData, tmp_path: Path) -> None:
    generate(GeneratorConfig(), tmp_path / "again")
    assert _hashes(tmp_path / "again") == _hashes(sample.result.output_dir)


@pytest.mark.slow
def test_different_seed_differs(sample: SampleData, tmp_path: Path) -> None:
    generate(GeneratorConfig(seed=7), tmp_path / "other")
    assert (tmp_path / "other" / "store_sales.csv").read_bytes() != \
           (sample.result.output_dir / "store_sales.csv").read_bytes()


def test_invalid_config_rejected() -> None:
    with pytest.raises(ValueError):
        GeneratorConfig(start_date=date(2026, 7, 10), end_date=date(2026, 7, 1)).validate()
