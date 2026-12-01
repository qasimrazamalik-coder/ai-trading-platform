# Reading list

Generated from `quant_os_core/docs_site/reading_list.py`.

## Foundations

- **Trading and Exchanges: Market Microstructure for Practitioners**, Larry Harris (2003). How markets, orders and liquidity actually work; read before writing a bot.
- **Quantitative Trading**, Ernest P. Chan (2008). A practical first book on building and testing a small systematic strategy.
- **Inside the Black Box**, Rishi K. Narang (2009). The parts of a quant trading system and how they fit together.
- **Finding Alphas: A Quantitative Approach to Building Trading Strategies**, Igor Tulchinsky et al. (2015). How a large shop searches for, tests and retires signals. Used in `quant_os_core.advanced.discovery`.
- **151 Trading Strategies**, Zura Kakushadze, Juan Andres Serur (2018). A broad catalogue of strategy families across asset classes.
- **LEAN**, QuantConnect (2015). Event-driven algorithmic trading engine. Licence: Apache-2.0.
- **Freqtrade / FreqAI**, Freqtrade contributors (2017). Crypto bot with adaptive ML retraining; ideas only, code not copied. Licence: GPL-3.0.
- **vectorbt**, Oleg Polakow (2020). Vectorised backtesting; ideas only. Licence: Apache-2.0 with Commons Clause.
- **NautilusTrader**, Nautech Systems (2021). High-performance event-driven trading platform; ideas only. Licence: LGPL-3.0.

## Machine learning for trading

- **101 Formulaic Alphas**, Zura Kakushadze (2016). Real formulaic alphas; the operator style behind the alpha toolkit. Used in `quant_os_core.advanced.alpha`.
- **Advances in Financial Machine Learning**, Marcos Lopez de Prado (2018). Labelling, meta-labelling, purged cross-validation and backtest overfitting. Used in `quant_os_core.ml.meta_labeling`.
- **Machine Learning for Algorithmic Trading (2nd edition)**, Stefan Jansen (2020). End-to-end ML workflow for trading with notebooks; the companion repository inspired this project. Used in `quant_os_core.ml`.
- **Machine Learning for Asset Managers**, Marcos Lopez de Prado (2020). Denoising covariance matrices, clustering and feature importance.
- **machine-learning-for-trading**, Stefan Jansen (2020). Notebooks for the book above. Licence: MIT.
- **Qlib**, Microsoft (2020). AI-oriented quant platform: formulaic factors and IC-based evaluation. Used in `quant_os_core.advanced.alpha`. Licence: MIT.
- **RD-Agent**, Microsoft (2024). LLM-driven research and development loop. Used in `quant_os_core.advanced.discovery`. Licence: MIT.

## Deep learning and forecasting

- **Deep Learning**, Ian Goodfellow, Yoshua Bengio, Aaron Courville (2016). The standard reference for the networks used in the deep zoo.
- **N-BEATS: Neural Basis Expansion Analysis for Interpretable Time Series Forecasting**, Boris N. Oreshkin, Dmitri Carpov, Nicolas Chapados, Yoshua Bengio (2020). Stacked backcast/forecast blocks. Used in `quant_os_core.forecasting.deep_forecast`.
- **DeepAR: Probabilistic Forecasting with Autoregressive Recurrent Networks**, David Salinas, Valentin Flunkert, Jan Gasthaus, Tim Januschowski (2020). Likelihood-based probabilistic forecasts. Used in `quant_os_core.forecasting.deep_zoo.probabilistic`.
- **Forecasting: Principles and Practice**, Rob J. Hyndman, George Athanasopoulos (2021). Honest forecasting and evaluation; free online. Used in `quant_os_core.forecasting`.
- **Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting**, Bryan Lim, Sercan O. Arik, Nicolas Loeff, Tomas Pfister (2021). Variable selection plus interpretable attention. Used in `quant_os_core.forecasting.deep_zoo.attention`.
- **TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis**, Haixu Wu et al. (2023). Folding a series by its periods into 2-D. Used in `quant_os_core.forecasting.deep_zoo.attention`.
- **KAN: Kolmogorov-Arnold Networks**, Ziming Liu et al. (2024). Learnable activation functions on edges. Used in `quant_os_core.forecasting.deep_zoo.mlp`.

## Reinforcement learning

- **Learning to Trade via Direct Reinforcement**, John Moody, Matthew Saffell (2001). The differential Sharpe ratio used as a reward. Used in `quant_os_core.rl.env`.
- **Proximal Policy Optimization Algorithms**, John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov (2017). Clipped policy updates. Used in `quant_os_core.rl.ppo`.
- **Reinforcement Learning: An Introduction (2nd edition)**, Richard S. Sutton, Andrew G. Barto (2018). The core theory behind every agent in the rl package. Used in `quant_os_core.rl`.
- **Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor**, Tuomas Haarnoja, Aurick Zhou, Pieter Abbeel, Sergey Levine (2018). Entropy-regularised off-policy learning. Used in `quant_os_core.rl.off_policy`.
- **FinRL**, AI4Finance Foundation (2020). Deep RL environments and agents for trading. Used in `quant_os_core.rl`. Licence: MIT.

## Market microstructure and execution

- **The Price Impact of Order Book Events**, Rama Cont, Arseniy Kukanov, Sasha Stoikov (2014). Order-flow imbalance. Used in `quant_os_core.execution.lob`.
- **Algorithmic and High-Frequency Trading**, Alvaro Cartea, Sebastian Jaimungal, Jose Penalva (2015). Optimal execution, market making and order-book models. Used in `quant_os_core.execution.lob`.
- **Trades, Quotes and Prices**, Jean-Philippe Bouchaud, Julius Bonart, Jonathan Donier, Martin Gould (2018). Price impact and order flow from the data up.
- **DeepLOB: Deep Convolutional Neural Networks for Limit Order Books**, Zihao Zhang, Stefan Zohren, Stephen Roberts (2019). Deep learning on raw order-book snapshots. Used in `quant_os_core.forecasting.deep_zoo.structured`.
- **Uniswap v3 Core**, Hayden Adams et al. (2021). Concentrated liquidity and tick math. Used in `quant_os_core.execution.amm`.
- **Hummingbot**, Hummingbot Foundation (2019). Market making and CEX/DEX connectors. Used in `quant_os_core.execution`. Licence: Apache-2.0.
- **hftbacktest**, nkaz001 (2023). Queue-position and latency-aware backtesting. Used in `quant_os_core.execution.lob`. Licence: MIT.

## Validation and overfitting

- **Learning from Time-Changing Data with Adaptive Windowing**, Albert Bifet, Ricard Gavalda (2007). ADWIN drift detection. Used in `quant_os_core.advanced.drift`.
- **The Deflated Sharpe Ratio**, David H. Bailey, Marcos Lopez de Prado (2014). Correcting a Sharpe ratio for the number of strategies tried. Used in `quant_os_core.desk.breaker`.
- **Adaptive Conformal Inference Under Distribution Shift**, Isaac Gibbs, Emmanuel Candes (2021). Prediction intervals that stay calibrated when markets change. Used in `quant_os_core.advanced.conformal`.

## Portfolio construction

- **Active Portfolio Management**, Richard C. Grinold, Ronald N. Kahn (1999). The fundamental law of active management and information ratios.
- **Quantitative Portfolio Management**, Michael Isichenko (2021). Forecast combination, risk models and portfolio optimisation in practice. Used in `quant_os_core.portfolio.allocation`.

## Islamic finance

- **An Introduction to Islamic Finance**, Muhammad Taqi Usmani (1998). Foundations of riba, gharar and permissible contracts. Used in `quant_os_core.shariah`.
- **Islamic Finance: Law, Economics, and Practice**, Mahmoud A. El-Gamal (2006). A critical, economics-first look at Islamic finance products.
