"""Deterministic Shariah compliance gate.

Every rule here is plain code so that it can be audited, tested and signed off by a
scholar. Language models may explain a decision but never make or override one.

Rule identifiers follow ``docs`` section 4 of the research report (R1-R17). Rules marked
"scholar-dependent" are configurable through :class:`ShariahProfile`; consensus rules are not.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum

from quant_os_core.instruments import AssetClass, Instrument, InstrumentType
from quant_os_core.risk_engine import RiskLimits


class Madhhab(StrEnum):
    """Compliance profile presets. Names describe scholarly positions, not people."""

    PK_HANAFI = "pk_hanafi"  # follows Darul Uloom Karachi (crypto disabled, 2026 fatwa)
    PERMISSIVE_SPOT_CRYPTO = "permissive_spot_crypto"  # scholars permitting spot crypto


ALLOWED_INSTRUMENT_TYPES: frozenset[InstrumentType] = frozenset(
    {InstrumentType.SPOT, InstrumentType.CASH}
)
BLOCKED_INSTRUMENT_TYPES: frozenset[InstrumentType] = frozenset(
    {
        InstrumentType.PERPETUAL,
        InstrumentType.FUTURE,
        InstrumentType.OPTION,
        InstrumentType.CFD,
        InstrumentType.BINARY,
    }
)
BLOCKED_ASSET_CLASSES: frozenset[AssetClass] = frozenset(
    {
        AssetClass.FUTURE,
        AssetClass.OPTION,
        AssetClass.CFD,
        AssetClass.BINARY,
        AssetClass.PREDICTION,
        AssetClass.INDEX,  # index products are derivatives; trade constituents or ETFs instead
    }
)
CORE_EXCLUDED_SECTORS: frozenset[str] = frozenset(
    {
        "alcohol",
        "pork",
        "conventional_finance",
        "conventional_insurance",
        "gambling",
        "adult_entertainment",
        "tobacco",
    }
)

# Token screen used when spot crypto is enabled (R13). Scholars who permit spot crypto still
# exclude tokens whose return is interest, whose purpose is gambling or a haram sector, or that
# embed a derivative. "meme" (no utility, pure price betting) is a judgement call kept here
# because it is the gharar/maysir case those scholars name most often; remove it per profile
# only with a scholar's sign-off.
CORE_EXCLUDED_CRYPTO_CATEGORIES: frozenset[str] = frozenset(
    {
        "lending",
        "yield",
        "interest_bearing_stablecoin",
        "gambling",
        "betting",
        "prediction",
        "adult",
        "alcohol",
        "leveraged_token",
        "derivative",
        "meme",
    }
)
# Spot crypto changes hands on the exchange ledger at the trade, so R9 has nothing to wait for.
SETTLES_ON_TRADE: frozenset[AssetClass] = frozenset({AssetClass.CRYPTO})


@dataclass(frozen=True, slots=True)
class CryptoAsset:
    """Inputs for the token screen (R13). Fill from the project's docs, not from price data."""

    symbol: str
    category: str
    pays_interest: bool = False  # lending/"earn" yield, interest-bearing stablecoin
    is_leveraged_token: bool = False  # e.g. BTC3L: holds perpetuals underneath
    has_utility: bool = True  # network, payment or asset backing beyond price speculation

    def __post_init__(self) -> None:
        if not self.symbol.strip() or not self.category.strip():
            raise ValueError("symbol and category are required")


@dataclass(frozen=True, slots=True)
class ShariahProfile:
    madhhab: Madhhab = Madhhab.PK_HANAFI
    allow_pre_settlement_resale: bool = True  # R9, AAOIFI SS21 clause 3/7
    max_interest_debt_to_market_cap: Decimal = Decimal("0.30")  # R6
    max_interest_cash_to_market_cap: Decimal = Decimal("0.30")  # R6
    max_noncompliant_revenue_ratio: Decimal = Decimal("0.05")  # R6
    min_tangible_asset_ratio: Decimal = Decimal("0.3333")  # R6, SS21 3/17-3/20
    extra_excluded_sectors: frozenset[str] = field(default_factory=frozenset)  # R7 optional
    extra_excluded_crypto_categories: frozenset[str] = field(default_factory=frozenset)  # R13
    # R6 owner exception: ETFs the owner approved by name because the ratio screen cannot
    # judge them (a sukuk fund, a physical-gold trust). ETFs only; every other instrument
    # and every other rule still applies. Recorded in the config and in GUARDRAILS.md.
    owner_approved_funds: frozenset[str] = field(default_factory=frozenset)
    # False only for the owner's conventional (non-halal) mode; see ``conventional``.
    halal: bool = True
    # True only for the owner's unrestricted simulation mode; see ``unrestricted``.
    simulation_unrestricted: bool = False

    def __post_init__(self) -> None:
        if self.simulation_unrestricted and self.halal:
            raise ValueError("an unrestricted profile can never be halal")

    @classmethod
    def conventional(cls) -> ShariahProfile:
        """Owner decision (2026-11-23): an optional conventional mode. Trades are NOT halal.

        It skips only the screens of what may be bought: the sector and AAOIFI ratio screens
        (R6, R7) and the crypto token screen (R13). Everything else stays enforced: spot only,
        no futures, options, CFDs, perpetuals or leveraged tokens (R1, R2), no margin or
        financing (R3, R5), no short selling (R4), no speculative forex (R10), licensed venues
        only (R14). Off by default; chosen with the ``shariah_mode`` setting.
        """

        return cls(
            madhhab=Madhhab.PERMISSIVE_SPOT_CRYPTO, allow_pre_settlement_resale=True, halal=False
        )

    @classmethod
    def spot_crypto_and_day_trading(cls) -> ShariahProfile:
        """Owner-selected profile: spot crypto on, same-day resale on, everything else halal.

        Futures, perpetuals, options, CFDs, binaries, margin and shorting stay blocked: those
        rules are not profile settings.
        """

        return cls(madhhab=Madhhab.PERMISSIVE_SPOT_CRYPTO, allow_pre_settlement_resale=True)

    @classmethod
    def unrestricted(cls) -> ShariahProfile:
        """Owner decision (2026-12-01): backtesting, paper trading and strategy testing only.

        Owner decision (2026-12-02): model training on the same unrestricted data is allowed.

        NOT halal. Every instrument and order type is allowed: futures, options, perpetuals,
        CFDs, forex, leveraged tokens, margin, financing and short selling (R1-R5, R10 and the
        R6, R7, R13 screens are skipped). Only R14 (licensed venue) stays. Leverage is capped
        by ``unrestricted_risk_limits`` and every other risk rule stays in force.

        Live use needs a third key on top of the two-key interlock (GUARDRAILS rule 17a):
        ``live_unrestricted_ack`` must equal ``LIVE_UNRESTRICTED_ACK``. Without it, raises
        ``ValueError`` when live trading is enabled, so every caller inherits the check.
        """

        from quant_os_core.settings import get_settings

        settings = get_settings()
        if settings.live_trading_enabled and (
            getattr(settings, "live_unrestricted_ack", "") != LIVE_UNRESTRICTED_ACK
        ):
            raise ValueError(
                "shariah_mode 'unrestricted' is paper and backtest only unless "
                "live_unrestricted_ack is set; live is on"
            )
        return cls(
            madhhab=Madhhab.PERMISSIVE_SPOT_CRYPTO,
            allow_pre_settlement_resale=True,
            halal=False,
            simulation_unrestricted=True,
        )

    @property
    def crypto_enabled(self) -> bool:
        return self.madhhab is Madhhab.PERMISSIVE_SPOT_CRYPTO

    @property
    def excluded_sectors(self) -> frozenset[str]:
        return CORE_EXCLUDED_SECTORS | self.extra_excluded_sectors

    @property
    def excluded_crypto_categories(self) -> frozenset[str]:
        return CORE_EXCLUDED_CRYPTO_CATEGORIES | self.extra_excluded_crypto_categories


@dataclass(frozen=True, slots=True)
class CompanyFinancials:
    """Inputs for the AAOIFI Standard 21 ratio screen (R6) and sector screen (R7)."""

    sector: str
    market_cap: Decimal
    interest_bearing_debt: Decimal
    interest_bearing_cash_and_securities: Decimal
    total_revenue: Decimal
    noncompliant_revenue: Decimal
    total_assets: Decimal
    tangible_assets: Decimal
    shares_outstanding: Decimal

    def __post_init__(self) -> None:
        positive = (self.market_cap, self.total_revenue, self.total_assets, self.shares_outstanding)
        if any(value <= 0 for value in positive):
            raise ValueError("market cap, revenue, assets and shares must be positive")
        non_negative = (
            self.interest_bearing_debt,
            self.interest_bearing_cash_and_securities,
            self.noncompliant_revenue,
            self.tangible_assets,
        )
        if any(value < 0 for value in non_negative):
            raise ValueError("balance-sheet inputs cannot be negative")


@dataclass(frozen=True, slots=True)
class ShariahDecision:
    allowed: bool
    rule_id: str
    reason: str


@dataclass(frozen=True, slots=True)
class ShariahOrderContext:
    """What the gate needs to know about the account when an order is proposed."""

    owned_quantity: Decimal
    free_cash: Decimal
    margin_enabled: bool = False
    financing_charge_rate: Decimal = Decimal("0")
    venue_licensed: bool = True
    settled_quantity: Decimal | None = None  # R9: owned units whose settlement has completed


_ALLOW = ShariahDecision(True, "OK", "passes all applicable Shariah rules")
_UNRESTRICTED = ShariahDecision(
    True,
    "UNR",
    "unrestricted simulation mode: not screened, not halal, "
    "paper, backtest and model training only",
)


class ShariahGate:
    """Runs before the risk engine; any rejection here is final."""

    def __init__(self, profile: ShariahProfile | None = None) -> None:
        self.profile = profile or ShariahProfile()

    def check_instrument(self, instrument: Instrument) -> ShariahDecision:
        if self.profile.simulation_unrestricted:
            return _UNRESTRICTED
        if instrument.instrument_type in BLOCKED_INSTRUMENT_TYPES:
            return ShariahDecision(
                False, "R2", f"{instrument.instrument_type} contracts are not permissible"
            )
        if instrument.asset_class in BLOCKED_ASSET_CLASSES:
            return ShariahDecision(False, "R2", f"{instrument.asset_class} products are blocked")
        if instrument.instrument_type not in ALLOWED_INSTRUMENT_TYPES:
            return ShariahDecision(False, "R1", "only spot ownership is permitted")
        if instrument.asset_class is AssetClass.CRYPTO and not self.profile.crypto_enabled:
            return ShariahDecision(
                False, "R13", "crypto is disabled for the selected profile (PK Hanafi default)"
            )
        if instrument.asset_class is AssetClass.FOREX:
            return ShariahDecision(
                False,
                "R10",
                "speculative FX is blocked; use genuine spot conversion at a licensed local venue",
            )
        return _ALLOW

    def screen_company(self, financials: CompanyFinancials) -> ShariahDecision:
        p = self.profile
        if financials.sector.strip().lower() in p.excluded_sectors:
            return ShariahDecision(False, "R7", f"sector '{financials.sector}' is excluded")
        debt_ratio = financials.interest_bearing_debt / financials.market_cap
        if debt_ratio >= p.max_interest_debt_to_market_cap:
            return ShariahDecision(
                False, "R6", f"interest debt/market cap {debt_ratio:.2%} >= limit"
            )
        cash_ratio = financials.interest_bearing_cash_and_securities / financials.market_cap
        if cash_ratio >= p.max_interest_cash_to_market_cap:
            return ShariahDecision(
                False, "R6", f"interest-bearing cash/market cap {cash_ratio:.2%} >= limit"
            )
        revenue_ratio = financials.noncompliant_revenue / financials.total_revenue
        if revenue_ratio >= p.max_noncompliant_revenue_ratio:
            return ShariahDecision(
                False, "R6", f"non-compliant revenue {revenue_ratio:.2%} >= limit"
            )
        tangible_ratio = financials.tangible_assets / financials.total_assets
        if tangible_ratio < p.min_tangible_asset_ratio:
            return ShariahDecision(
                False, "R6", f"tangible assets {tangible_ratio:.2%} below one third"
            )
        return _ALLOW

    def screen_crypto(self, asset: CryptoAsset) -> ShariahDecision:
        if not self.profile.crypto_enabled:
            return ShariahDecision(False, "R13", "crypto is disabled for the selected profile")
        category = asset.category.strip().lower()
        if category in self.profile.excluded_crypto_categories:
            return ShariahDecision(False, "R13", f"token category '{category}' is excluded")
        if asset.pays_interest:
            return ShariahDecision(False, "R13", "token return is interest (riba)")
        if asset.is_leveraged_token:
            return ShariahDecision(False, "R2", "leveraged tokens hold derivatives")
        if not asset.has_utility:
            return ShariahDecision(False, "R13", "no utility or backing; pure price betting")
        return _ALLOW

    def check_order(
        self,
        instrument: Instrument,
        *,
        is_sell: bool,
        quantity: Decimal,
        notional: Decimal,
        context: ShariahOrderContext,
        financials: CompanyFinancials | None = None,
        crypto_asset: CryptoAsset | None = None,
    ) -> ShariahDecision:
        if self.profile.simulation_unrestricted:  # only the venue rule stays (R14)
            if not context.venue_licensed:
                return ShariahDecision(
                    False, "R14", "venue is not licensed in the user's jurisdiction"
                )
            return _UNRESTRICTED
        instrument_decision = self.check_instrument(instrument)
        # Selling an already-owned asset to exit is always allowed, even if it was delisted
        # from the compliant list; buying more is not.
        exiting_owned = is_sell and quantity <= context.owned_quantity
        if not instrument_decision.allowed and not exiting_owned:
            return instrument_decision
        if context.margin_enabled:
            return ShariahDecision(False, "R3", "margin accounts are not permissible (riba)")
        if context.financing_charge_rate > 0:
            return ShariahDecision(
                False, "R5", "positions with financing or swap charges are blocked"
            )
        if not context.venue_licensed:
            return ShariahDecision(False, "R14", "venue is not licensed in the user's jurisdiction")
        if is_sell:
            if quantity > context.owned_quantity:
                return ShariahDecision(False, "R4", "short selling is not permissible")
            strict = not self.profile.allow_pre_settlement_resale
            if strict and instrument.asset_class not in SETTLES_ON_TRADE:
                settled = context.settled_quantity
                if settled is None or quantity > settled:
                    return ShariahDecision(
                        False, "R9", "selling before settlement is blocked by this profile"
                    )
            return _ALLOW
        if notional > context.free_cash:
            return ShariahDecision(
                False, "R3", "order exceeds free cash; leverage is not permitted"
            )
        if not self.profile.halal:  # conventional mode: no R6, R7 or R13 screens
            if instrument.asset_class is AssetClass.CRYPTO:
                derivative = _derivative_token(instrument, crypto_asset)
                if derivative:
                    return ShariahDecision(False, "R2", derivative)
            return ShariahDecision(True, "CONV", "conventional mode: not screened, not halal")
        if instrument.asset_class in {AssetClass.EQUITY, AssetClass.ETF}:
            approved = (
                instrument.asset_class is AssetClass.ETF
                and instrument.instrument_id.symbol.upper() in self.profile.owner_approved_funds
            )
            if financials is None and approved:
                return ShariahDecision(True, "R6", "owner-approved fund (no ratio screen applies)")
            if financials is None:
                return ShariahDecision(False, "R6", "no screening data; cannot verify compliance")
            screen = self.screen_company(financials)
            if not screen.allowed:
                return screen
        if instrument.asset_class is AssetClass.CRYPTO:
            if crypto_asset is None:
                return ShariahDecision(False, "R13", "no token profile; cannot verify compliance")
            token = self.screen_crypto(crypto_asset)
            if not token.allowed:
                return token
        return _ALLOW


_DERIVATIVE_CATEGORIES = frozenset({"leveraged_token", "derivative", "perpetual"})
_LEVERAGED_SYMBOL = re.compile(r"\d+[LS]$")  # BTC3L, ETH5S


def _derivative_token(instrument: Instrument, asset: CryptoAsset | None) -> str:
    """Why a token counts as a derivative (R2), or '' when it does not.

    Applies in both modes. Without a token profile nothing is known, so the buy is refused.
    """

    if asset is None:
        return "no token profile; cannot rule out a leveraged or derivative token"
    if asset.is_leveraged_token or asset.category.strip().lower() in _DERIVATIVE_CATEGORIES:
        return "leveraged and derivative tokens hold derivatives"
    base = instrument.instrument_id.symbol.upper().split("/")[0].split("-")[0]
    up_down = len(base) >= 5 and base.endswith(("UP", "DOWN"))  # BTCUP, not JUP
    if _LEVERAGED_SYMBOL.search(base) or base.endswith(("BULL", "BEAR")) or up_down:
        return f"'{base}' is named like a leveraged token"
    return ""


def halal_risk_limits(**overrides: Decimal) -> RiskLimits:
    """Risk-engine limits with leverage and short selling switched off (R3, R4)."""

    params: dict[str, Decimal] = {
        "max_position_fraction": Decimal("0.20"),
        "max_daily_loss_fraction": Decimal("0.03"),
        "max_drawdown_fraction": Decimal("0.15"),
    }
    params.update(overrides)
    for locked in ("max_gross_leverage", "max_net_leverage"):
        if locked in params:
            raise ValueError(f"{locked} is fixed at 1.0 in halal mode")
    return RiskLimits(
        max_gross_leverage=Decimal("1.0"),
        max_net_leverage=Decimal("1.0"),
        allow_short=False,
        **params,  # type: ignore[arg-type]
    )


MAX_UNRESTRICTED_LEVERAGE = Decimal("4.0")  # Reg T intraday ceiling; owner decision 2026-12-01
# Third key for live unrestricted trading (GUARDRAILS rule 17a, owner decision 2026-12-01).
LIVE_UNRESTRICTED_ACK = "I_ACCEPT_LEVERAGE_DERIVATIVES_AND_SHORT_SELLING_RISK"


def unrestricted_risk_limits(
    leverage: Decimal = Decimal("2.0"), **overrides: Decimal
) -> RiskLimits:
    """Risk limits for the unrestricted simulation mode: shorts on, leverage up to 4x.

    Default 2x (Reg T overnight). Position, daily-loss and drawdown limits match halal mode.
    """

    if not Decimal("1.0") <= leverage <= MAX_UNRESTRICTED_LEVERAGE:
        raise ValueError(f"leverage must be between 1.0 and {MAX_UNRESTRICTED_LEVERAGE}")
    params: dict[str, Decimal] = {
        "max_position_fraction": Decimal("0.20"),
        "max_daily_loss_fraction": Decimal("0.03"),
        "max_drawdown_fraction": Decimal("0.15"),
    }
    params.update(overrides)
    return RiskLimits(
        max_gross_leverage=leverage,
        max_net_leverage=leverage,
        allow_short=True,
        **params,  # type: ignore[arg-type]
    )


def purification_amount(financials: CompanyFinancials, shares_held: Decimal) -> Decimal:
    """AAOIFI SS21 3/4/6/4: (non-compliant income / shares outstanding) x shares held."""

    if shares_held < 0:
        raise ValueError("shares_held cannot be negative")
    return financials.noncompliant_revenue / financials.shares_outstanding * shares_held
