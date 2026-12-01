"""Shariah compliance gate: deterministic rules evaluated before any risk check."""

from quant_os_core.shariah.rules import (
    CORE_EXCLUDED_CRYPTO_CATEGORIES,
    CompanyFinancials,
    CryptoAsset,
    Destination,
    Madhhab,
    ShariahDecision,
    ShariahGate,
    ShariahOrderContext,
    ShariahProfile,
    halal_risk_limits,
    purification_amount,
    unrestricted_risk_limits,
)

__all__ = [
    "CORE_EXCLUDED_CRYPTO_CATEGORIES",
    "CompanyFinancials",
    "CryptoAsset",
    "Destination",
    "Madhhab",
    "ShariahDecision",
    "ShariahGate",
    "ShariahOrderContext",
    "ShariahProfile",
    "halal_risk_limits",
    "purification_amount",
    "unrestricted_risk_limits",
]
