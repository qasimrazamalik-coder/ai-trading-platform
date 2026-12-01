"""Catalog of every quant, ML, DL and RL technique the platform has or plans.

The API (`GET /zoo`) and the web dashboard read this list. An entry marked ``implemented``
names the module that holds it; tests import every such module so the catalog cannot drift
from the code. ``planned`` entries carry the roadmap phase from
``docs/superpowers/specs/2026-12-01-state-of-the-art-roadmap-design.md``.

No technique here can size, approve or send an order: models propose or rank, the entry
pipeline decides (AGENTS.md).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Literal, TypedDict

Status = Literal["implemented", "planned"]

FAMILIES = (
    "statistics",
    "signal_processing",
    "state_space",
    "drift_detection",
    "dependence",
    "regimes",
    "classical_ml",
    "deep_forecasting",
    "foundation_models",
    "ensembles",
    "optimisation",
    "online_learning",
    "reinforcement_learning",
    "alpha_discovery",
    "microstructure",
    "execution",
    "portfolio",
    "validation",
    "data",
)


@dataclass(frozen=True, slots=True)
class ZooEntry:
    key: str
    name: str
    family: str
    status: Status
    module: str | None = None
    phase: int = 0
    inspired_by: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _done(key: str, name: str, family: str, module: str, inspired_by: str = "") -> ZooEntry:
    return ZooEntry(key, name, family, "implemented", module, 0, inspired_by)


def _plan(key: str, name: str, family: str, phase: int, inspired_by: str = "") -> ZooEntry:
    return ZooEntry(key, name, family, "planned", None, phase, inspired_by)


_A = "quant_os_core.advanced."
_DZ = "quant_os_core.forecasting.deep_zoo."
_RL = "quant_os_core.rl."

CATALOG: tuple[ZooEntry, ...] = (
    # Statistics and simulation
    _done(
        "monte_carlo",
        "Monte Carlo paths (GBM, block bootstrap)",
        "statistics",
        _A + "montecarlo",
        "Politis & Romano 1994",
    ),
    _done(
        "quantile_regression",
        "Quantile regression",
        "statistics",
        _A + "quantile",
        "Koenker & Bassett 1978",
    ),
    _done("garch", "GARCH volatility", "statistics", "quant_os_core.forecasting.volatility"),
    _done(
        "conformal",
        "Conformal intervals (split, adaptive ACI, CQR)",
        "statistics",
        _A + "conformal",
        "Gibbs & Candes 2021; Romano et al. 2019",
    ),
    # Signal processing
    _done("fourier", "Fourier dominant cycles and band-pass", "signal_processing", _A + "spectral"),
    _done(
        "wavelets",
        "Wavelet transform and denoising (Haar, db2)",
        "signal_processing",
        _A + "spectral",
        "Donoho & Johnstone 1994",
    ),
    # State space
    _done(
        "kalman", "Kalman filter (local level, dynamic hedge ratio)", "state_space", _A + "filters"
    ),
    _done(
        "particle_filter", "Particle filter (stochastic volatility)", "state_space", _A + "filters"
    ),
    # Drift
    _done("adwin", "ADWIN drift detector", "drift_detection", _A + "drift", "Bifet & Gavalda 2007"),
    _done("page_hinkley", "Page-Hinkley drift detector", "drift_detection", _A + "drift"),
    # Dependence
    _done("copulas", "Gaussian and Student-t copulas", "dependence", _A + "copulas"),
    # Regimes
    _done("hmm", "Hidden Markov model regimes", "regimes", "quant_os_core.regimes.hmm"),
    _done("gmm", "Gaussian mixture regimes", "regimes", "quant_os_core.regimes.gmm"),
    _done(
        "change_points", "Change-point detection", "regimes", "quant_os_core.regimes.change_points"
    ),
    # Classical ML
    _done(
        "gradient_boosting",
        "XGBoost / LightGBM / CatBoost",
        "classical_ml",
        "quant_os_core.ml.classical",
    ),
    _done(
        "meta_labeling",
        "Meta-labelling",
        "classical_ml",
        "quant_os_core.ml.meta_labeling",
        "Lopez de Prado 2018",
    ),
    _done(
        "active_learning",
        "Active learning (uncertainty sampling)",
        "classical_ml",
        _A + "online",
    ),
    _done(
        "symbolic_regression",
        "Genetic symbolic regression",
        "alpha_discovery",
        _A + "symbolic",
        "gplearn, PySR",
    ),
    # Deep forecasting
    _done(
        "nbeats",
        "N-BEATS",
        "deep_forecasting",
        "quant_os_core.forecasting.deep_forecast",
        "Oreshkin et al. 2020",
    ),
    _done(
        "sequence_nets",
        "LSTM / GRU / TCN / Transformer / PatchTST / iTransformer style",
        "deep_forecasting",
        "quant_os_core.ml.deep",
    ),
    _done("nhits", "N-HiTS", "deep_forecasting", _DZ + "mlp", "Challu et al. 2023"),
    _done(
        "tft",
        "Temporal Fusion Transformer",
        "deep_forecasting",
        _DZ + "attention",
        "Lim et al. 2021",
    ),
    _done("timesnet", "TimesNet", "deep_forecasting", _DZ + "attention", "Wu et al. 2023"),
    _done("timemixer", "TimeMixer", "deep_forecasting", _DZ + "attention", "Wang et al. 2024"),
    _done("deepar", "DeepAR", "deep_forecasting", _DZ + "probabilistic", "Salinas et al. 2020"),
    _done("cnn_1d_2d_3d", "1D / 2D / 3D CNNs", "deep_forecasting", _DZ + "structured"),
    _done(
        "deeplob", "DeepLOB", "microstructure", _DZ + "structured", "Zhang, Zohren & Roberts 2019"
    ),
    _done("kan", "Kolmogorov-Arnold networks", "deep_forecasting", _DZ + "mlp", "Liu et al. 2024"),
    _done("moe", "Mixture of experts", "deep_forecasting", _DZ + "mlp"),
    _done(
        "bnn",
        "Bayesian neural networks (Bayes-by-backprop, MC dropout)",
        "deep_forecasting",
        _DZ + "probabilistic",
    ),
    _done(
        "neural_ode", "Neural ODEs", "deep_forecasting", _DZ + "probabilistic", "Chen et al. 2018"
    ),
    _done("diffusion", "Diffusion forecasters", "deep_forecasting", _DZ + "probabilistic"),
    _done("gnn_gat", "GNN / GAT across assets", "deep_forecasting", _DZ + "structured"),
    _done("multi_task", "Multi-task learning", "deep_forecasting", _DZ + "mlp"),
    _done("self_supervised", "Self-supervised pretraining", "deep_forecasting", _DZ + "learning"),
    _done(
        "transfer_continual", "Transfer and continual learning", "online_learning", _DZ + "learning"
    ),
    _done("hypernetworks", "Hypernetworks", "optimisation", _RL + "hyper"),
    _done("nas", "Neural architecture search", "optimisation", _RL + "nas"),
    # Foundation models
    _done(
        "foundation_adapters",
        "Chronos / TimesFM / Kronos adapters",
        "foundation_models",
        "quant_os_core.ml.foundation",
    ),
    # Ensembles
    _done("ensemble", "Model ensembles", "ensembles", "quant_os_core.ml.ensemble"),
    _done(
        "stacking_blending",
        "Stacking and blending (purged time-series folds, NNLS)",
        "ensembles",
        _A + "stacking",
    ),
    # Optimisation and online learning
    _done(
        "bayesian_optimisation", "Bayesian optimisation (GP + EI)", "optimisation", _A + "bayesopt"
    ),
    _done(
        "bandits", "UCB1, Thompson, LinUCB contextual bandits", "online_learning", _A + "bandits"
    ),
    _done(
        "online_meta_learning",
        "Online learning (RLS) and expert weighting (Hedge, Fixed Share)",
        "online_learning",
        _A + "online",
    ),
    _done("neuroevolution", "Neuro-evolution", "optimisation", _RL + "evolution"),
    # Reinforcement learning
    _done(
        "portfolio_env",
        "Portfolio RL environment (gym-style)",
        "reinforcement_learning",
        _RL + "env",
    ),
    _done("ppo", "PPO", "reinforcement_learning", _RL + "ppo", "FinRL"),
    _done("sac", "SAC", "reinforcement_learning", _RL + "off_policy", "FinRL"),
    _done("td3", "TD3", "reinforcement_learning", _RL + "off_policy", "FinRL"),
    _done(
        "constrained_rl", "Constrained RL (Lagrangian risk)", "reinforcement_learning", _RL + "ppo"
    ),
    _done("model_based_rl", "Model-based RL", "reinforcement_learning", _RL + "model_based"),
    _done("multi_agent_rl", "Multi-agent RL", "reinforcement_learning", _RL + "multi_agent"),
    _done(
        "distributed_rl",
        "Distributed RL (synchronous data-parallel rollouts)",
        "reinforcement_learning",
        _RL + "ppo",
    ),
    # Alpha discovery
    _done(
        "formulaic_alphas",
        "Formulaic alpha operators, Alpha158-lite and IC scoring",
        "alpha_discovery",
        _A + "alpha",
        "Microsoft Qlib Alpha158; Kakushadze 2016",
    ),
    _done(
        "auto_alpha_search",
        "Automated alpha discovery loop (search, Bonferroni, holdout, ledger)",
        "alpha_discovery",
        _A + "discovery",
        "Microsoft Qlib, RD-Agent",
    ),
    _plan(
        "auto_alpha_agent",
        "Automated alpha research agent",
        "alpha_discovery",
        2,
        "Microsoft RD-Agent",
    ),
    _plan(
        "champion_challenger_auto",
        "Autonomous champion-challenger loop",
        "alpha_discovery",
        2,
        "FreqAI",
    ),
    # Microstructure and execution
    _done(
        "microstructure_strategies",
        "Microstructure signals",
        "microstructure",
        "quant_os_core.strategies.microstructure",
    ),
    _done(
        "queue_model",
        "Queue position and latency model",
        "microstructure",
        "quant_os_core.execution.lob",
        "hftbacktest",
    ),
    _done(
        "cex_execution",
        "Realistic CEX execution (order book walk, fees, latency, exchange rules)",
        "execution",
        "quant_os_core.execution.lob",
        "Hummingbot, ccxt",
    ),
    _done(
        "dex_execution",
        "DEX AMM execution (Uniswap v2/v3 math, gas, sandwich exposure; simulated)",
        "execution",
        "quant_os_core.execution.amm",
        "Hummingbot",
    ),
    # Portfolio
    _done(
        "portfolio_optimisation",
        "Mean-variance / risk parity optimisation",
        "portfolio",
        "quant_os_core.portfolio.optimization",
    ),
    _done(
        "dynamic_allocation",
        "Dynamic capital allocation",
        "portfolio",
        "quant_os_core.portfolio.allocation",
    ),
    # Data and tools
    _done(
        "onchain_data",
        "Read-only EVM on-chain data (JSON-RPC, Uniswap pool readers)",
        "data",
        "quant_os_core.market_data.onchain",
    ),
    _done(
        "macro_data",
        "Macro and crypto data (FRED, World Bank, CoinGecko) with publication-lag joins",
        "data",
        "quant_os_core.market_data.macro",
    ),
    _done(
        "mcp_research_tools",
        "Read-only MCP research tools for AI assistants",
        "data",
        "quant_os_core.mcp_research_tools",
    ),
    # Validation
    _done(
        "deflated_sharpe",
        "Deflated Sharpe and sealed holdout",
        "validation",
        "quant_os_core.desk.breaker",
        "Bailey & Lopez de Prado 2014",
    ),
    _done("walk_forward", "Walk-forward tournament", "validation", "quant_os_core.ml.tournament"),
)


def catalog(*, family: str | None = None, status: Status | None = None) -> list[ZooEntry]:
    """Return catalog entries, optionally filtered by family and status."""
    if family is not None and family not in FAMILIES:
        raise ValueError(f"unknown family: {family}")
    return [
        entry
        for entry in CATALOG
        if (family is None or entry.family == family) and (status is None or entry.status == status)
    ]


class ZooSummary(TypedDict):
    total: int
    implemented: int
    planned: int
    families: dict[str, int]


def summary() -> ZooSummary:
    """Counts by status and by family, for dashboards."""
    by_status = Counter(entry.status for entry in CATALOG)
    by_family = Counter(entry.family for entry in CATALOG)
    return {
        "total": len(CATALOG),
        "implemented": by_status["implemented"],
        "planned": by_status["planned"],
        "families": dict(sorted(by_family.items())),
    }
