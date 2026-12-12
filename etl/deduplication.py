"""Duplicate-candidate detection: flag, never delete.

Why not simply hash every row and drop repeats? Because two genuine customers
can pay ₦5,000 on the same terminal 40 seconds apart. Their rows look alike,
but they have DIFFERENT RRNs, and both payments are real money. Deleting one
would understate sales. So we flag only on strong evidence:

    D_EXACT_ROW   every mapped value identical to an earlier row (re-exported row)
    D_STRONG_KEY  same strong identifier as an earlier row:
                    POS: provider + terminal + RRN, or provider + transaction_id
    D_ID_REUSED   sales: same sale_id, different content (keying error or system bug)

The FIRST occurrence stays duplicate_status NONE; later ones become SUSPECTED,
with ``duplicate_of_row`` pointing at the first. Only a human can confirm.
Near-duplicates with different identifiers are deliberately NOT flagged here;
if one lacks a payment counterpart, Phase 6 reports it as an anomaly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from etl.issues import Issue


@dataclass(frozen=True)
class DedupInput:
    source_row: int
    raw_key: tuple[str, ...]  # all mapped raw values, stripped, in column order
    record: dict[str, Any]


def flag_duplicates(source_type: str, rows: list[DedupInput]) -> list[Issue]:
    """Return D_* issues for accepted rows of one file (first occurrence unflagged)."""
    issues: list[Issue] = []
    first_exact: dict[tuple[str, ...], int] = {}
    first_key: dict[tuple, int] = {}
    first_txid: dict[tuple, int] = {}
    first_sale: dict[str, int] = {}
    for r in rows:
        if r.raw_key in first_exact:
            issues.append(Issue("D_EXACT_ROW", "Identical to an earlier row", r.source_row,
                                related_row=first_exact[r.raw_key]))
            continue
        first_exact[r.raw_key] = r.source_row
        rec = r.record
        if source_type == "pos":
            provider = rec.get("payment_provider")
            if rec.get("rrn_norm"):
                key = (provider, rec.get("terminal_id_norm"), rec["rrn_norm"])
                if key in first_key:
                    issues.append(Issue("D_STRONG_KEY", "Same provider, terminal and RRN as an earlier row",
                                        r.source_row, "rrn", rec.get("rrn", ""), related_row=first_key[key]))
                    continue
                first_key[key] = r.source_row
            if rec.get("transaction_id_norm"):
                key2 = (provider, rec["transaction_id_norm"])
                if key2 in first_txid:
                    issues.append(Issue("D_STRONG_KEY", "Same provider and transaction_id as an earlier row",
                                        r.source_row, "transaction_id", rec.get("transaction_id", ""),
                                        related_row=first_txid[key2]))
                    continue
                first_txid[key2] = r.source_row
        elif source_type == "sales":
            sid = rec.get("sale_id_norm")
            if sid:
                if sid in first_sale:
                    issues.append(Issue("D_ID_REUSED", "sale_id already used by an earlier, different row",
                                        r.source_row, "sale_id", rec.get("sale_id", ""), related_row=first_sale[sid]))
                    continue
                first_sale[sid] = r.source_row
    return issues


def bank_reference_reuse(rows: list[tuple[int, str, str, tuple[str, ...]]]) -> list[Issue]:
    """Warn (not a duplicate) when a bank_ref recurs on a DIFFERENT line of the same account.

    Some banks legitimately share a reference between a fee and its VAT line, so
    this is a warning for review, never a duplicate flag. Input tuples:
    (source_row, account_masked, bank_ref_norm, raw_key).
    """
    seen: dict[tuple[str, str], tuple[int, tuple[str, ...]]] = {}
    issues: list[Issue] = []
    for src, acct, ref, raw_key in rows:
        if not ref:
            continue
        k = (acct, ref)
        if k in seen and seen[k][1] != raw_key:
            issues.append(Issue("W_BANK_REF_REUSED", "bank_ref reused on a different line", src, "bank_ref", ref,
                                related_row=seen[k][0]))
        else:
            seen.setdefault(k, (src, raw_key))
    return issues
