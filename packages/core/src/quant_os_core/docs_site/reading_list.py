"""Reading list: books, papers and open-source projects behind the platform.

Entries give title, authors and year only (no ISBNs or DOIs) so nothing here is invented;
look editions up at your library or publisher. ``used_in`` names the module that applies an
idea, so a reader can go from the reference to the code. Licences are noted for projects
because the platform reimplements ideas and never copies code from copyleft projects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Kind = Literal["book", "paper", "project"]


@dataclass(frozen=True, slots=True)
class Reference:
    kind: Kind
    topic: str
    title: str
    authors: str
    year: int
    why: str
    used_in: str = ""
    licence: str = ""


TOPICS = (
    "Foundations",
    "Machine learning for trading",
    "Deep learning and forecasting",
    "Reinforcement learning",
    "Market microstructure and execution",
    "Validation and overfitting",
    "Portfolio construction",
    "Islamic finance",
)

READING_LIST: tuple[Reference, ...] = (
    # Foundations
    Reference(
        "book",
        "Foundations",
        "Trading and Exchanges: Market Microstructure for Practitioners",
        "Larry Harris",
        2003,
        "How markets, orders and liquidity actually work; read before writing a bot.",
    ),
    Reference(
        "book",
        "Foundations",
        "Quantitative Trading",
        "Ernest P. Chan",
        2008,
        "A practical first book on building and testing a small systematic strategy.",
    ),
    Reference(
        "book",
        "Foundations",
        "Inside the Black Box",
        "Rishi K. Narang",
        2009,
        "The parts of a quant trading system and how they fit together.",
    ),
    Reference(
        "book",
        "Foundations",
        "Finding Alphas: A Quantitative Approach to Building Trading Strategies",
        "Igor Tulchinsky et al.",
        2015,
        "How a large shop searches for, tests and retires signals.",
        "quant_os_core.advanced.discovery",
    ),
    Reference(
        "book",
        "Foundations",
        "151 Trading Strategies",
        "Zura Kakushadze, Juan Andres Serur",
        2018,
        "A broad catalogue of strategy families across asset classes.",
    ),
    # ML for trading
    Reference(
        "book",
        "Machine learning for trading",
        "Machine Learning for Algorithmic Trading (2nd edition)",
        "Stefan Jansen",
        2020,
        "End-to-end ML workflow for trading with notebooks; the companion repository "
        "inspired this project.",
        "quant_os_core.ml",
    ),
    Reference(
        "book",
        "Machine learning for trading",
        "Advances in Financial Machine Learning",
        "Marcos Lopez de Prado",
        2018,
        "Labelling, meta-labelling, purged cross-validation and backtest overfitting.",
        "quant_os_core.ml.meta_labeling",
    ),
    Reference(
        "book",
        "Machine learning for trading",
        "Machine Learning for Asset Managers",
        "Marcos Lopez de Prado",
        2020,
        "Denoising covariance matrices, clustering and feature importance.",
    ),
    Reference(
        "paper",
        "Machine learning for trading",
        "101 Formulaic Alphas",
        "Zura Kakushadze",
        2016,
        "Real formulaic alphas; the operator style behind the alpha toolkit.",
        "quant_os_core.advanced.alpha",
    ),
    # Deep learning
    Reference(
        "book",
        "Deep learning and forecasting",
        "Deep Learning",
        "Ian Goodfellow, Yoshua Bengio, Aaron Courville",
        2016,
        "The standard reference for the networks used in the deep zoo.",
    ),
    Reference(
        "book",
        "Deep learning and forecasting",
        "Forecasting: Principles and Practice",
        "Rob J. Hyndman, George Athanasopoulos",
        2021,
        "Honest forecasting and evaluation; free online.",
        "quant_os_core.forecasting",
    ),
    Reference(
        "paper",
        "Deep learning and forecasting",
        "Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting",
        "Bryan Lim, Sercan O. Arik, Nicolas Loeff, Tomas Pfister",
        2021,
        "Variable selection plus interpretable attention.",
        "quant_os_core.forecasting.deep_zoo.attention",
    ),
    Reference(
        "paper",
        "Deep learning and forecasting",
        "N-BEATS: Neural Basis Expansion Analysis for Interpretable Time Series Forecasting",
        "Boris N. Oreshkin, Dmitri Carpov, Nicolas Chapados, Yoshua Bengio",
        2020,
        "Stacked backcast/forecast blocks.",
        "quant_os_core.forecasting.deep_forecast",
    ),
    Reference(
        "paper",
        "Deep learning and forecasting",
        "DeepAR: Probabilistic Forecasting with Autoregressive Recurrent Networks",
        "David Salinas, Valentin Flunkert, Jan Gasthaus, Tim Januschowski",
        2020,
        "Likelihood-based probabilistic forecasts.",
        "quant_os_core.forecasting.deep_zoo.probabilistic",
    ),
    Reference(
        "paper",
        "Deep learning and forecasting",
        "TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis",
        "Haixu Wu et al.",
        2023,
        "Folding a series by its periods into 2-D.",
        "quant_os_core.forecasting.deep_zoo.attention",
    ),
    Reference(
        "paper",
        "Deep learning and forecasting",
        "KAN: Kolmogorov-Arnold Networks",
        "Ziming Liu et al.",
        2024,
        "Learnable activation functions on edges.",
        "quant_os_core.forecasting.deep_zoo.mlp",
    ),
    # RL
    Reference(
        "book",
        "Reinforcement learning",
        "Reinforcement Learning: An Introduction (2nd edition)",
        "Richard S. Sutton, Andrew G. Barto",
        2018,
        "The core theory behind every agent in the rl package.",
        "quant_os_core.rl",
    ),
    Reference(
        "paper",
        "Reinforcement learning",
        "Proximal Policy Optimization Algorithms",
        "John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov",
        2017,
        "Clipped policy updates.",
        "quant_os_core.rl.ppo",
    ),
    Reference(
        "paper",
        "Reinforcement learning",
        "Soft Actor-Critic: Off-Policy Maximum "
        "Entropy Deep Reinforcement Learning with a Stochastic Actor",
        "Tuomas Haarnoja, Aurick Zhou, Pieter Abbeel, Sergey Levine",
        2018,
        "Entropy-regularised off-policy learning.",
        "quant_os_core.rl.off_policy",
    ),
    Reference(
        "paper",
        "Reinforcement learning",
        "Learning to Trade via Direct Reinforcement",
        "John Moody, Matthew Saffell",
        2001,
        "The differential Sharpe ratio used as a reward.",
        "quant_os_core.rl.env",
    ),
    # Microstructure
    Reference(
        "book",
        "Market microstructure and execution",
        "Algorithmic and High-Frequency Trading",
        "Alvaro Cartea, Sebastian Jaimungal, Jose Penalva",
        2015,
        "Optimal execution, market making and order-book models.",
        "quant_os_core.execution.lob",
    ),
    Reference(
        "book",
        "Market microstructure and execution",
        "Trades, Quotes and Prices",
        "Jean-Philippe Bouchaud, Julius Bonart, Jonathan Donier, Martin Gould",
        2018,
        "Price impact and order flow from the data up.",
    ),
    Reference(
        "paper",
        "Market microstructure and execution",
        "The Price Impact of Order Book Events",
        "Rama Cont, Arseniy Kukanov, Sasha Stoikov",
        2014,
        "Order-flow imbalance.",
        "quant_os_core.execution.lob",
    ),
    Reference(
        "paper",
        "Market microstructure and execution",
        "DeepLOB: Deep Convolutional Neural Networks for Limit Order Books",
        "Zihao Zhang, Stefan Zohren, Stephen Roberts",
        2019,
        "Deep learning on raw order-book snapshots.",
        "quant_os_core.forecasting.deep_zoo.structured",
    ),
    Reference(
        "paper",
        "Market microstructure and execution",
        "Uniswap v3 Core",
        "Hayden Adams et al.",
        2021,
        "Concentrated liquidity and tick math.",
        "quant_os_core.execution.amm",
    ),
    # Validation
    Reference(
        "paper",
        "Validation and overfitting",
        "The Deflated Sharpe Ratio",
        "David H. Bailey, Marcos Lopez de Prado",
        2014,
        "Correcting a Sharpe ratio for the number of strategies tried.",
        "quant_os_core.desk.breaker",
    ),
    Reference(
        "paper",
        "Validation and overfitting",
        "Adaptive Conformal Inference Under Distribution Shift",
        "Isaac Gibbs, Emmanuel Candes",
        2021,
        "Prediction intervals that stay calibrated when markets change.",
        "quant_os_core.advanced.conformal",
    ),
    Reference(
        "paper",
        "Validation and overfitting",
        "Learning from Time-Changing Data with Adaptive Windowing",
        "Albert Bifet, Ricard Gavalda",
        2007,
        "ADWIN drift detection.",
        "quant_os_core.advanced.drift",
    ),
    # Portfolio
    Reference(
        "book",
        "Portfolio construction",
        "Active Portfolio Management",
        "Richard C. Grinold, Ronald N. Kahn",
        1999,
        "The fundamental law of active management and information ratios.",
    ),
    Reference(
        "book",
        "Portfolio construction",
        "Quantitative Portfolio Management",
        "Michael Isichenko",
        2021,
        "Forecast combination, risk models and portfolio optimisation in practice.",
        "quant_os_core.portfolio.allocation",
    ),
    # Islamic finance
    Reference(
        "book",
        "Islamic finance",
        "An Introduction to Islamic Finance",
        "Muhammad Taqi Usmani",
        1998,
        "Foundations of riba, gharar and permissible contracts.",
        "quant_os_core.shariah",
    ),
    Reference(
        "book",
        "Islamic finance",
        "Islamic Finance: Law, Economics, and Practice",
        "Mahmoud A. El-Gamal",
        2006,
        "A critical, economics-first look at Islamic finance products.",
    ),
    # Projects
    Reference(
        "project",
        "Machine learning for trading",
        "machine-learning-for-trading",
        "Stefan Jansen",
        2020,
        "Notebooks for the book above.",
        licence="MIT",
    ),
    Reference(
        "project",
        "Machine learning for trading",
        "Qlib",
        "Microsoft",
        2020,
        "AI-oriented quant platform: formulaic factors and IC-based evaluation.",
        "quant_os_core.advanced.alpha",
        licence="MIT",
    ),
    Reference(
        "project",
        "Machine learning for trading",
        "RD-Agent",
        "Microsoft",
        2024,
        "LLM-driven research and development loop.",
        "quant_os_core.advanced.discovery",
        licence="MIT",
    ),
    Reference(
        "project",
        "Reinforcement learning",
        "FinRL",
        "AI4Finance Foundation",
        2020,
        "Deep RL environments and agents for trading.",
        "quant_os_core.rl",
        licence="MIT",
    ),
    Reference(
        "project",
        "Market microstructure and execution",
        "Hummingbot",
        "Hummingbot Foundation",
        2019,
        "Market making and CEX/DEX connectors.",
        "quant_os_core.execution",
        licence="Apache-2.0",
    ),
    Reference(
        "project",
        "Market microstructure and execution",
        "hftbacktest",
        "nkaz001",
        2023,
        "Queue-position and latency-aware backtesting.",
        "quant_os_core.execution.lob",
        licence="MIT",
    ),
    Reference(
        "project",
        "Foundations",
        "LEAN",
        "QuantConnect",
        2015,
        "Event-driven algorithmic trading engine.",
        licence="Apache-2.0",
    ),
    Reference(
        "project",
        "Foundations",
        "Freqtrade / FreqAI",
        "Freqtrade contributors",
        2017,
        "Crypto bot with adaptive ML retraining; ideas only, code not copied.",
        licence="GPL-3.0",
    ),
    Reference(
        "project",
        "Foundations",
        "NautilusTrader",
        "Nautech Systems",
        2021,
        "High-performance event-driven trading platform; ideas only.",
        licence="LGPL-3.0",
    ),
    Reference(
        "project",
        "Foundations",
        "vectorbt",
        "Oleg Polakow",
        2020,
        "Vectorised backtesting; ideas only.",
        licence="Apache-2.0 with Commons Clause",
    ),
)


def by_topic() -> dict[str, list[Reference]]:
    """Entries grouped by topic, in ``TOPICS`` order; projects listed after literature."""
    grouped: dict[str, list[Reference]] = {topic: [] for topic in TOPICS}
    for ref in sorted(READING_LIST, key=lambda r: (r.kind == "project", r.year)):
        grouped[ref.topic].append(ref)
    return grouped
