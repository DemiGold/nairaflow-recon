"""Column-mapping profiles: find the header row and map columns to canonical fields.

Different banks and providers name the same thing differently ("Value Date",
"VAL DATE", "Value Dt."). A *profile* (config/column_mappings/*.toml) lists, for
each canonical field, the header aliases that mean it, plus format rules
(date order, default timezone, bank amount layout, constants).

Matching is exact after a documented normalisation of header text, never
fuzzy: a near-miss header is reported as missing so a human maps it, rather
than the system guessing that "Amount Paid" means gross or net.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from etl.issues import Clarification
from etl.normalization import DATE_ORDERS
from etl.schemas import BANK_AMOUNT_MODES, ONE_OF, SCHEMAS, SOURCE_TYPES, field_names
from utils.config import CONFIG_DIR, ConfigError, load_toml

PROFILE_DIR = CONFIG_DIR / "column_mappings"


def normalize_header(text: str) -> str:
    """'Txn. Amount (₦)' -> 'txn amount'; 'VALUE_DATE' -> 'value date'."""
    t = (text or "").replace("₦", " ").lower()
    t = re.sub(r"\b(ngn|naira)\b", " ", t)
    return " ".join(re.sub(r"[^a-z0-9]+", " ", t).split())


@dataclass(frozen=True)
class MappingProfile:
    """How one merchant's export layout maps onto a canonical source schema."""

    name: str
    source_type: str
    columns: dict[str, tuple[str, ...]]
    constants: dict[str, str] = field(default_factory=dict)
    date_order: str = "auto"
    default_timezone: str = "Africa/Lagos"  # or "provider" (POS: per-provider config)
    amount_mode: str = "separate"  # bank only
    delimiter: str | None = None
    header_search_rows: int = 20
    description: str = ""

    def __post_init__(self) -> None:
        if self.source_type not in SOURCE_TYPES:
            raise ConfigError(f"Profile {self.name}: unknown source_type {self.source_type!r}")
        known = set(field_names(self.source_type))
        unknown = (set(self.columns) | set(self.constants)) - known
        if unknown:
            raise ConfigError(f"Profile {self.name}: unknown canonical fields {sorted(unknown)}")
        if self.date_order not in DATE_ORDERS:
            raise ConfigError(f"Profile {self.name}: date_order must be one of {DATE_ORDERS}")
        if self.amount_mode not in BANK_AMOUNT_MODES:
            raise ConfigError(f"Profile {self.name}: amount_mode must be one of {tuple(BANK_AMOUNT_MODES)}")
        seen: dict[str, str] = {}
        for fname, aliases in self.columns.items():
            for alias in aliases:
                key = normalize_header(alias)
                if key in seen and seen[key] != fname:
                    raise ConfigError(f"Profile {self.name}: alias {alias!r} used for both {seen[key]} and {fname}")
                seen[key] = fname

    @property
    def alias_lookup(self) -> dict[str, str]:
        return {normalize_header(a): f for f, aliases in self.columns.items() for a in aliases}


def load_profile(path: Path) -> MappingProfile:
    data = load_toml(path)
    try:
        p = data["profile"]
        ts = data.get("timestamps", {})
        return MappingProfile(
            name=p["name"], source_type=p["source_type"], description=p.get("description", ""),
            columns={k: tuple(v) for k, v in data["columns"].items()},
            constants={k: str(v) for k, v in data.get("constants", {}).items()},
            date_order=ts.get("date_order", "auto"), default_timezone=ts.get("default_timezone", "Africa/Lagos"),
            amount_mode=data.get("amounts", {}).get("mode", "separate"),
            delimiter=p.get("delimiter"), header_search_rows=int(p.get("header_search_rows", 20)),
        )
    except KeyError as exc:
        raise ConfigError(f"Profile {path.name} missing key {exc}") from exc


def load_profile_by_name(name: str) -> MappingProfile:
    if not re.fullmatch(r"[a-z0-9_]+", name):
        raise ConfigError(f"Invalid profile name {name!r}")
    return load_profile(PROFILE_DIR / f"{name}.toml")


@dataclass
class HeaderDetection:
    header_index: int | None  # index into ExtractedTable.rows
    matches: int
    clarification: Clarification | None = None


def detect_header(rows: list[list[str]], profile: MappingProfile) -> HeaderDetection:
    """The header is the first row (within the search window) with the most alias hits.

    Rows above it are preamble (bank name, period, account) and are reported,
    not treated as data.
    """
    lookup = profile.alias_lookup
    best_idx, best = None, 0
    for i, row in enumerate(rows[: profile.header_search_rows]):
        hits = len({lookup[h] for h in (normalize_header(c) for c in row) if h in lookup})
        if hits > best:
            best_idx, best = i, hits
    if best_idx is None or best < 2:
        sample = [c for c in (rows[0] if rows else []) if c.strip()][:12]
        return HeaderDetection(None, best, Clarification(
            "C_HEADER_NOT_FOUND",
            f"No header row for profile '{profile.name}' found in the first {profile.header_search_rows} rows. "
            "Choose a different profile or map the columns manually.",
            evidence={"first_row": sample}))
    return HeaderDetection(best_idx, best)


@dataclass
class ColumnResolution:
    field_to_index: dict[str, int]
    constants: dict[str, str]
    unmapped_headers: list[str]
    clarifications: list[Clarification]


def resolve_columns(header: list[str], profile: MappingProfile,
                    overrides: dict[str, str] | None = None) -> ColumnResolution:
    """Map header cells to canonical fields.

    Precedence: explicit user overrides (canonical -> exact header text) >
    profile aliases. Constants supply fields absent from the file (e.g. a
    single-provider report with no provider column).
    """
    overrides = overrides or {}
    lookup = profile.alias_lookup
    by_field: dict[str, list[int]] = {}
    norm_headers = [normalize_header(h) for h in header]
    override_targets = {normalize_header(v): k for k, v in overrides.items()}
    for idx, nh in enumerate(norm_headers):
        if not nh:
            continue
        fname = override_targets.get(nh) or lookup.get(nh)
        if fname:
            by_field.setdefault(fname, []).append(idx)
    clarifications: list[Clarification] = []
    for fname, idxs in by_field.items():
        if len(idxs) > 1:
            clarifications.append(Clarification(
                "C_DUPLICATE_COLUMN_MAPPING",
                f"Columns {[header[i] for i in idxs]} all map to '{fname}'. Which one should be used?",
                field=fname, options=tuple(header[i] for i in idxs)))
    field_to_index = {f: idxs[0] for f, idxs in by_field.items() if len(idxs) == 1}
    constants = {f: v for f, v in profile.constants.items() if f not in field_to_index}

    # Fields with several candidate columns are present (just ambiguous): not "missing".
    available = set(by_field) | set(constants)
    missing = [f.name for f in SCHEMAS[profile.source_type] if f.required and f.name not in available]
    for group in ONE_OF.get(profile.source_type, ()):
        if not available & set(group):
            missing.append(" or ".join(group))
    if profile.source_type == "bank":
        mode_fields = BANK_AMOUNT_MODES[profile.amount_mode]
        if not available & set(mode_fields):
            missing.append(" / ".join(mode_fields) + f" (amount mode '{profile.amount_mode}')")
    if missing:
        clarifications.append(Clarification(
            "C_MISSING_COLUMNS",
            f"Required fields not found: {', '.join(missing)}. Map them to columns in the file.",
            options=tuple(h for h in header if h.strip()), evidence={"missing": missing}))
    mapped = set(field_to_index.values())
    unmapped = [h for i, h in enumerate(header) if h.strip() and i not in mapped]
    return ColumnResolution(field_to_index, constants, unmapped, clarifications)
