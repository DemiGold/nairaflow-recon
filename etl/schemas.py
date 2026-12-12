"""Canonical field definitions for the three data sources.

This is the system's contract (docs/03): what NairaFlow needs, independent of
how any merchant's file names its columns. Merchant-specific naming lives in
mapping profiles (config/column_mappings/), never here.

Field kinds and how they are normalised (etl/normalization.py):

    text       stripped string
    reference  stripped string + comparison form (``<name>_norm``)
    amount     integer kobo (``<name minus _ngn>_kobo``)
    timestamp  UTC instant + raw text + timezone source (audit trail)
    date       calendar date (bank value date; no timezone conversion)
    method     canonical payment method via configured aliases
    status     internal POS status via the provider's status map
    provider   configured provider code
    account    masked account identifier (last 4 digits only)
    drcr       DR/CR indicator for signed-amount bank layouts
"""

from __future__ import annotations

from dataclasses import dataclass

SOURCE_TYPES = ("sales", "pos", "bank")


@dataclass(frozen=True)
class FieldSpec:
    name: str
    kind: str
    required: bool = False


SCHEMAS: dict[str, tuple[FieldSpec, ...]] = {
    "sales": (
        FieldSpec("sale_id", "reference", True),
        FieldSpec("transaction_timestamp", "timestamp", True),
        FieldSpec("branch_name", "text", True),
        FieldSpec("cashier_id", "text", True),
        FieldSpec("payment_method", "method", True),
        FieldSpec("expected_amount_ngn", "amount", True),
        FieldSpec("reference_note", "text"),
        FieldSpec("payment_reference", "reference"),
        FieldSpec("terminal_id", "reference"),
    ),
    "pos": (
        FieldSpec("transaction_id", "reference"),
        FieldSpec("terminal_id", "reference", True),
        FieldSpec("rrn", "reference"),
        FieldSpec("transaction_time", "timestamp", True),
        FieldSpec("settlement_time", "timestamp"),
        FieldSpec("gross_amount_ngn", "amount", True),
        FieldSpec("fee_deducted_ngn", "amount"),
        FieldSpec("net_settled_ngn", "amount"),
        FieldSpec("status", "status", True),
        FieldSpec("payment_provider", "provider", True),
    ),
    "bank": (
        FieldSpec("bank_ref", "reference", True),
        FieldSpec("value_date", "date", True),
        FieldSpec("narration", "text", True),
        FieldSpec("credit_amount_ngn", "amount"),  # 'separate' amount mode
        FieldSpec("debit_amount_ngn", "amount"),  # 'separate' amount mode
        FieldSpec("amount_ngn", "amount"),  # 'signed' amount mode
        FieldSpec("dr_cr", "drcr"),  # optional indicator column in 'signed' mode
        FieldSpec("balance_ngn", "amount"),
        FieldSpec("bank_name", "text", True),
        FieldSpec("account_identifier", "account", True),
    ),
}

# At least one field of each group must be mapped AND non-empty per row.
ONE_OF: dict[str, tuple[tuple[str, ...], ...]] = {"pos": (("rrn", "transaction_id"),)}

# Bank amount layouts: which amount fields the mapping must provide.
BANK_AMOUNT_MODES: dict[str, tuple[str, ...]] = {
    "separate": ("credit_amount_ngn", "debit_amount_ngn"),  # at least one mapped
    "signed": ("amount_ngn",),
}

# Fields whose leading zeros matter (warn if Excel stored them as numbers).
IDENTIFIER_FIELDS = frozenset({"sale_id", "payment_reference", "terminal_id", "transaction_id", "rrn", "bank_ref"})


def field_names(source_type: str) -> tuple[str, ...]:
    return tuple(f.name for f in SCHEMAS[source_type])


def spec(source_type: str, name: str) -> FieldSpec:
    for f in SCHEMAS[source_type]:
        if f.name == name:
            return f
    raise KeyError(f"{source_type}.{name}")


def kobo_column(field_name: str) -> str:
    """Canonical column for an amount field: 'gross_amount_ngn' -> 'gross_amount_kobo'."""
    return field_name[:-4] + "_kobo" if field_name.endswith("_ngn") else field_name + "_kobo"
