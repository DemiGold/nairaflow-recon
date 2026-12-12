"""Loading of configuration-driven business rules.

Business rules (fee schedules, provider status vocabularies, settlement lags,
calendars) live in TOML files under ``config/``, never in code. TOML is read
with the standard-library ``tomllib`` (Python 3.11+), so no extra dependency
is needed.

Monetary values and rates are written as **strings** in TOML (e.g.
``rate_percent = "0.50"``) because TOML numbers are parsed as binary floats.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from utils.money import FeeSchedule, naira_to_kobo

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "config"

INTERNAL_POS_STATUSES = frozenset({"APPROVED", "PENDING", "FAILED", "REVERSED", "SETTLED"})
SETTLEMENT_MODES = frozenset({"per_transaction", "terminal_daily_batch", "merchant_daily_batch"})


class ConfigError(ValueError):
    """Raised when a configuration file is missing or invalid."""


@dataclass(frozen=True)
class ProviderConfig:
    """One payment provider as configured for one merchant."""

    code: str
    display_name: str
    default_timezone: str
    settlement_mode: str
    settlement_lag_business_days: int
    overdue_after_business_days: int
    settlement_account: str
    fee_schedule: FeeSchedule
    status_map: dict[str, str] = field(default_factory=dict)
    narration_keywords: tuple[str, ...] = ()

    def to_internal_status(self, native_status: str) -> str:
        """Map a provider-native status label to the internal vocabulary.

        Matching is case-sensitive on purpose: providers' vocabularies are
        configured exactly as they appear in their exports.

        Raises:
            ConfigError: If the label is not configured (never guess).
        """
        try:
            return self.status_map[native_status.strip()]
        except KeyError as exc:
            raise ConfigError(
                f"Unmapped status {native_status!r} for provider {self.code}"
            ) from exc


def load_toml(path: Path) -> dict[str, Any]:
    """Read a TOML file, raising ConfigError with a clear message on failure."""
    if not path.is_file():
        raise ConfigError(f"Configuration file not found: {path}")
    with path.open("rb") as fh:
        try:
            return tomllib.load(fh)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"Invalid TOML in {path.name}: {exc}") from exc


def load_providers(path: Path | None = None) -> dict[str, ProviderConfig]:
    """Load and validate provider configuration.

    Args:
        path: TOML file; defaults to ``config/providers.toml``.

    Returns:
        Mapping of provider code to ProviderConfig.
    """
    data = load_toml(path or CONFIG_DIR / "providers.toml")
    providers: dict[str, ProviderConfig] = {}
    for code, raw in data.get("providers", {}).items():
        try:
            fee_raw = raw["fee"]
            cap = fee_raw.get("cap_ngn")
            schedule = FeeSchedule(
                rate_percent=Decimal(str(fee_raw["rate_percent"])),
                min_fee_kobo=naira_to_kobo(str(fee_raw.get("min_fee_ngn", "0.00"))),
                cap_kobo=naira_to_kobo(str(cap)) if cap not in (None, "") else None,
            )
            if isinstance(fee_raw["rate_percent"], float):
                raise ConfigError("rate_percent must be a string, not a TOML float")
            status_map = {str(k): str(v) for k, v in raw["status_map"].items()}
            bad = set(status_map.values()) - INTERNAL_POS_STATUSES
            if bad:
                raise ConfigError(f"Unknown internal statuses {sorted(bad)}")
            mode = raw["settlement_mode"]
            if mode not in SETTLEMENT_MODES:
                raise ConfigError(f"Unknown settlement_mode {mode!r}")
            providers[code] = ProviderConfig(
                code=code,
                display_name=raw.get("display_name", code),
                default_timezone=raw["default_timezone"],
                settlement_mode=mode,
                settlement_lag_business_days=int(raw["settlement_lag_business_days"]),
                overdue_after_business_days=int(raw["overdue_after_business_days"]),
                settlement_account=raw["settlement_account"],
                fee_schedule=schedule,
                status_map=status_map,
                narration_keywords=tuple(raw.get("narration_keywords", ())),
            )
        except (KeyError, TypeError) as exc:
            raise ConfigError(f"Provider {code!r} is missing or has invalid field: {exc}") from exc
    if not providers:
        raise ConfigError("No providers configured")
    return providers


def load_business_rules(path: Path | None = None) -> dict[str, Any]:
    """Load general business rules (calendar, payment methods, limits)."""
    return load_toml(path or CONFIG_DIR / "business_rules.toml")
