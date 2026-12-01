"""Reinforcement learning for portfolio research (roadmap phase 4, PyTorch extra for agents).

Agents learn target portfolio weights inside ``rl.env.PortfolioEnv``, a research simulator.
Nothing here sizes or sends an order: a learned policy can only become a trade by being
turned into a ``TradePlan`` and passing the full entry pipeline (AGENTS.md).
"""
