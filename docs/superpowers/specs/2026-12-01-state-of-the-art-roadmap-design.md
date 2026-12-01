# State-of-the-art research platform: roadmap design

Date: 2026-12-01. Owner request: turn the bot into an open-source research platform that
covers modern quant, ML, deep learning, reinforcement learning, microstructure, CEX/DEX
execution and automated alpha discovery, testable in backtest, paper and (behind the keys)
live, with a frontend that drives it.

## Intent

- Open-source research for the owner, for other traders and for GitHub contributors.
- Every technique must be runnable and comparable, not just present: a method earns a place in
  trading only by beating the current champion out of sample (existing champion/challenger
  gate, deflated Sharpe, PBO, Monte Carlo).
- Halal mode stays the default; conventional and unrestricted modes cover the rest.

## Goals

1. One model zoo: every forecaster, filter, detector, allocator and agent behind a small set of
   protocols, listed in a catalog the API and frontend read.
2. Automated loop: alpha discovery -> challenger -> gate -> paper -> (keys) live, scheduled.
3. Realistic execution: CEX fees, queue position and slippage; DEX AMM quoting (constant
   product and concentrated liquidity), gas and MEV-aware slippage.
4. Frontend: model zoo leaderboard, strategy lab (configure, backtest, compare), live/paper
   status, tests (vitest unit, Playwright e2e).
5. Release: docs site with SEO/AEO (schema.org, sitemap, llms.txt), reading list (books and
   papers), contribution guide.

## Non-goals and anti-goals

- No code copied from GPL/LGPL/Commons-Clause projects (Freqtrade, NautilusTrader, vectorbt).
  Ideas are reimplemented; permissive projects (Qlib, RD-Agent, FinRL, Hummingbot, LEAN,
  hftbacktest, ML4T) may be referenced with attribution.
- No model may size, approve or send an order (AGENTS.md table stands).
- Failure even if it "works": a technique that reaches trading without passing the gate, a
  test that hits the network, or a live path that runs without the keys.

## Constraints

GUARDRAILS.md (rules 17a/17b added 2026-12-01: unrestricted live needs a third key; DEX signs
only behind the interlock). Python 3.12, NumPy core with optional extras (`ml`, `dl`, new
`rl`, `chain`); CI coverage >= 94%; money is `Decimal`; no network in tests.

## Approaches considered

1. **Wrap big frameworks** (install Qlib, FinRL, Hummingbot, NautilusTrader as engines).
   Fast breadth, but four incompatible runtimes, heavy installs and licence friction.
2. **Native zoo with optional heavy backends** (chosen). NumPy implementations for classical
   methods, PyTorch extra for deep models, optional adapters (ccxt, web3, stable-baselines3)
   loaded lazily. One protocol, one gate, testable in CI.
3. **Notebook collection** (ML4T style). Great for learning, does not trade.

## Phases

| Phase | Scope | Package |
|---|---|---|
| 1 (done) | Classical toolkit: FFT and wavelets, Kalman and particle filters, ADWIN and Page-Hinkley drift, Gaussian/Student-t copulas, quantile regression, Monte Carlo paths, bandits (UCB, Thompson, LinUCB), Bayesian optimisation (GP + EI); model catalog + API + frontend panel | `quant_os_core.advanced`, `quant_os_core.zoo` |
| 2 (done) | Automated alpha discovery: formulaic alpha operators (Qlib Alpha158 style), genetic symbolic regression, IC/RankIC scoring, ledger dedup; stacking/blending meta-learner; conformal intervals; online and meta learning | `advanced.alpha`, `.symbolic`, `.stacking`, `.conformal`, `.online`, `.discovery`; LLM-driven RD-Agent loop and scheduled auto-promotion still planned |
| 3 (done) | Deep forecasting zoo (PyTorch extra): TFT, TimesNet, N-HiTS, DeepAR, TimeMixer, KAN, MoE, Bayesian NN (MC dropout), neural ODE, diffusion forecaster, GNN/GAT across assets, 1D/2D/3D CNNs, multi-task, self-supervised pretraining, transfer and continual learning | `forecasting.deep_zoo` |
| 4 (done) | Reinforcement learning: gymnasium env over the backtester; PPO, SAC, TD3; constrained RL (Lagrangian risk), model-based RL, multi-agent; neuro-evolution; NAS and hypernetworks as tuners | `rl` (extra `rl`) |
| 5 (done) | Microstructure and execution: LOB features, DeepLOB, queue model (hftbacktest ideas), realistic CEX (ccxt) and DEX (Uniswap v2/v3 math, gas, slippage) execution, dynamic capital allocation | `execution.venues`, `execution.amm` |
| 6 (done) | Data, MCP and APIs: more providers, on-chain reads, macro data, new read-only MCP tools | `market_data`, `mcp_server` |
| 7 (done) | Frontend strategy lab with tests | `apps/web` |
| 8 (done) | Open-source release: docs site, SEO/AEO, reading list, contribution guide | `docs/site` |

Each phase ships on its own branch with tests, CHANGELOG and docs, and wires new methods into
the zoo catalog with status `implemented`; planned ones stay listed as `planned`.

## Phase 1 detail (this change)

- `advanced/spectral.py`: FFT dominant cycles, band-pass, Haar/db2 discrete wavelet transform
  with soft-threshold denoising.
- `advanced/filters.py`: Kalman local-level and dynamic regression (pairs hedge ratio),
  bootstrap particle filter for stochastic volatility.
- `advanced/drift.py`: ADWIN and Page-Hinkley detectors (streaming `update(x) -> bool`).
- `advanced/copulas.py`: Gaussian and Student-t copula fit on pseudo-observations, sampling,
  tail dependence.
- `advanced/quantile.py`: linear quantile regression (pinball loss), multi-quantile fit.
- `advanced/montecarlo.py`: GBM paths, stationary block bootstrap, drawdown distribution.
- `advanced/bandits.py`: UCB1, Thompson (Beta/Gaussian), LinUCB contextual bandit.
- `advanced/bayesopt.py`: Gaussian-process Bayesian optimisation with expected improvement.
- `zoo/catalog.py`: catalog of every technique with family, status, module, and source idea;
  API route `GET /zoo` and a frontend "Model zoo" panel.

## Left to the builder

Numerical details (priors, kernels, thresholds) as long as defaults are documented and tested
on synthetic data with known answers.
