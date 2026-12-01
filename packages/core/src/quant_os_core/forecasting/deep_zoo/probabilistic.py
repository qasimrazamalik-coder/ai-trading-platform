"""Probabilistic deep forecasters: DeepAR, Bayesian MLPs, MC dropout, diffusion and neural ODEs.

Every model follows the deep-zoo contract so it plugs into ``ModelSpec`` / ``train_deep``:

* constructor ``(input_size, lookback, ...)``;
* ``forward(x)`` takes a float tensor shaped ``(batch, lookback, input_size)`` and returns a
  ``(batch,)`` one-step point forecast (the predictive mean).

The probabilistic models also expose ``nll(x, y)`` (their proper training loss, a scalar) and
``sample(x, n_samples, generator=None)`` returning ``(n_samples, batch)`` draws from the
one-step predictive distribution. ``train_deep`` fits ``forward`` with MSE, which only trains
the mean; train on ``nll`` to learn the spread.

Models, reimplemented from the papers (no code copied from any repository):

* ``DeepAR``: LSTM encoder with a Gaussian or Student-t likelihood head, after Salinas et al.
  (2020), "DeepAR: Probabilistic forecasting with autoregressive recurrent networks".
* ``BayesLinear`` / ``BayesianMLPForecaster``: Bayes by backprop, after Blundell et al. (2015),
  "Weight uncertainty in neural networks", with the local reparameterisation trick of Kingma,
  Salimans and Welling (2015).
* ``MCDropoutForecaster``: dropout kept on at prediction time, after Gal and Ghahramani (2016),
  "Dropout as a Bayesian approximation".
* ``DiffusionForecaster``: a compact conditional DDPM over the scalar next value, after Ho et
  al. (2020) and in the spirit of TimeGrad (Rasul et al., 2021) and CSDI (Tashiro et al., 2021).
* ``NeuralODEForecaster``: an ODE-RNN (Rubanova et al., 2019) whose hidden state follows a
  learned vector field (Chen et al., 2018) integrated by a fixed-step RK4 written in torch.

Defaults are small (CPU, well under 50k parameters). Research only: nothing here sizes or
sends an order.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

try:
    import torch
    from torch import nn
    from torch.distributions import Distribution, Normal, StudentT
except ImportError as exc:  # pragma: no cover - optional dependency
    raise RuntimeError(
        "PyTorch is required for quant_os_core.forecasting.deep_zoo.probabilistic; "
        "install quant-os[dl]"
    ) from exc

Likelihood = Literal["gaussian", "student_t"]
Schedule = Literal["cosine", "linear"]

_MIN_SCALE = 1e-4


# ---------------------------------------------------------------- helpers


def _check_window(x: torch.Tensor, input_size: int, lookback: int) -> None:
    if x.ndim != 3 or x.shape[1] != lookback or x.shape[2] != input_size:
        raise ValueError(
            f"x must be shaped (batch, {lookback}, {input_size}); got {tuple(x.shape)}"
        )


def _check_sizes(input_size: int, lookback: int) -> None:
    if input_size < 1 or lookback < 1:
        raise ValueError("input_size and lookback must be >= 1")


def _check_n(n_samples: int) -> None:
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")


@contextmanager
def _rng_from(generator: torch.Generator | None) -> Iterator[None]:
    """Run torch's global sampling under a seed drawn from ``generator``, then restore it.

    ``torch.distributions`` samplers do not accept a generator; this keeps them reproducible
    without disturbing the caller's global RNG state.
    """

    if generator is None:
        yield
        return
    seed = int(torch.randint(0, 2**31 - 1, (1,), generator=generator).item())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        yield


def _mlp_dropout(h: torch.Tensor, p: float, generator: torch.Generator | None) -> torch.Tensor:
    """Inverted dropout that is always on (MC dropout) and honours ``generator``."""

    keep = (torch.rand(h.shape, generator=generator, dtype=h.dtype) >= p).to(h.dtype)
    return h * keep / (1.0 - p)


def _gaussian_nll(y: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (torch.log(std) + 0.5 * ((y - mean) / std) ** 2 + 0.5 * math.log(2.0 * math.pi)).mean()


# ---------------------------------------------------------------- DeepAR


class DeepAR(nn.Module):
    """LSTM over the window and a parametric likelihood head for the next value.

    The head emits a location, a softplus scale and, for ``likelihood="student_t"``, degrees
    of freedom ``df = 2 + softplus(.)`` so the variance always exists. ``forward`` returns the
    location, which is the predictive mean for both likelihoods (``df > 2 > 1``).

    The paper trains on every step of a long series with teacher forcing; under the zoo
    contract each window carries one target, so ``nll`` scores the one-step-ahead value.
    """

    def __init__(
        self,
        input_size: int,
        lookback: int,
        hidden: int = 32,
        layers: int = 1,
        likelihood: Likelihood = "gaussian",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        _check_sizes(input_size, lookback)
        if hidden < 1 or layers < 1:
            raise ValueError("hidden and layers must be >= 1")
        if likelihood not in ("gaussian", "student_t"):
            raise ValueError("likelihood must be 'gaussian' or 'student_t'")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.input_size = input_size
        self.lookback = lookback
        self.likelihood: Likelihood = likelihood
        self.lstm = nn.LSTM(
            input_size, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0
        )
        self.head = nn.Linear(hidden, 3 if likelihood == "student_t" else 2)

    def _params(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        _check_window(x, self.input_size, self.lookback)
        out, _ = self.lstm(x)
        raw: torch.Tensor = self.head(out[:, -1, :])
        loc = raw[:, 0]
        scale = nn.functional.softplus(raw[:, 1]) + _MIN_SCALE
        df = 2.0 + nn.functional.softplus(raw[:, 2]) + _MIN_SCALE if raw.shape[1] == 3 else None
        return loc, scale, df

    def distribution(self, x: torch.Tensor) -> Distribution:
        """The one-step predictive distribution, batch shape ``(batch,)``."""

        loc, scale, df = self._params(x)
        if df is None:
            return Normal(loc, scale)
        return StudentT(df, loc, scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        loc, _, _ = self._params(x)
        return loc

    def nll(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Mean negative log-likelihood of ``y`` (shape ``(batch,)``)."""

        log_prob: torch.Tensor = self.distribution(x).log_prob(y)
        return -log_prob.mean()

    def sample(
        self, x: torch.Tensor, n_samples: int, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        _check_n(n_samples)
        dist = self.distribution(x)
        with _rng_from(generator):
            draws: torch.Tensor = dist.sample((n_samples,))
        return draws

    def sample_paths(
        self,
        x: torch.Tensor,
        horizon: int,
        n_samples: int,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Ancestral multi-step sampling, shape ``(n_samples, batch, horizon)``.

        Each draw is appended to the window (the oldest step drops off) and fed back, as in
        DeepAR's prediction range. This needs the window to hold only the target series, so it
        requires ``input_size == 1``; with extra channels their future values are unknown and a
        ``ValueError`` is raised. The fed-back draw is on the target's scale, so inputs and
        target must share one scaling.
        """

        if self.input_size != 1:
            raise ValueError("sample_paths needs input_size == 1 (the window is the series)")
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        _check_n(n_samples)
        _check_window(x, self.input_size, self.lookback)
        batch = x.shape[0]
        window = x.repeat(n_samples, 1, 1)  # row s * batch + j is sample s of series j
        steps: list[torch.Tensor] = []
        with _rng_from(generator):
            for _ in range(horizon):
                draw: torch.Tensor = self.distribution(window).sample()
                steps.append(draw)
                window = torch.cat([window[:, 1:, :], draw.view(-1, 1, 1)], dim=1)
        return torch.stack(steps, dim=-1).view(n_samples, batch, horizon)


# ---------------------------------------------------------------- Bayes by backprop


class BayesLinear(nn.Module):
    """Linear layer with a factorised Gaussian posterior over weights and biases.

    The posterior std is ``softplus(rho)``; the prior is ``N(0, prior_std^2)`` on every weight.
    ``forward`` uses the local reparameterisation trick: it samples the pre-activations, whose
    mean and variance follow from the weight posterior, so each example gets independent
    weight noise and the gradient variance is lower than sampling one weight matrix per batch.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        prior_std: float = 1.0,
        init_std: float = 0.05,
    ) -> None:
        super().__init__()
        if in_features < 1 or out_features < 1:
            raise ValueError("in_features and out_features must be >= 1")
        if prior_std <= 0 or init_std <= 0:
            raise ValueError("prior_std and init_std must be > 0")
        self.prior_std = prior_std
        bound = 1.0 / math.sqrt(in_features)
        rho = math.log(math.expm1(init_std))  # softplus(rho) == init_std
        self.weight_mu = nn.Parameter(
            torch.empty(out_features, in_features).uniform_(-bound, bound)
        )
        self.weight_rho = nn.Parameter(torch.full((out_features, in_features), rho))
        self.bias_mu = nn.Parameter(torch.empty(out_features).uniform_(-bound, bound))
        self.bias_rho = nn.Parameter(torch.full((out_features,), rho))

    def forward(
        self, x: torch.Tensor, sample: bool = True, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        mean = nn.functional.linear(x, self.weight_mu, self.bias_mu)
        if not sample:
            return mean
        w_var = nn.functional.softplus(self.weight_rho) ** 2
        b_var = nn.functional.softplus(self.bias_rho) ** 2
        var = nn.functional.linear(x * x, w_var, b_var)
        eps = torch.randn(mean.shape, generator=generator, dtype=mean.dtype)
        return mean + torch.sqrt(var + 1e-12) * eps

    def kl(self) -> torch.Tensor:
        """Closed-form KL(posterior || prior), summed over every weight and bias."""

        total = torch.zeros(())
        for mu, rho in ((self.weight_mu, self.weight_rho), (self.bias_mu, self.bias_rho)):
            std = nn.functional.softplus(rho)
            total = (
                total
                + (
                    math.log(self.prior_std)
                    - torch.log(std)
                    + (std**2 + mu**2) / (2.0 * self.prior_std**2)
                    - 0.5
                ).sum()
            )
        return total


class BayesianMLPForecaster(nn.Module):
    """Flattened window through ``BayesLinear`` layers, with learned homoscedastic noise.

    ``forward`` is one stochastic pass in training mode and the mean of ``mc_samples`` passes
    in eval mode (seeded by ``seed`` unless a generator is passed, so predictions repeat).
    ``nll`` is the minibatch ELBO loss: Gaussian NLL plus ``KL / (num_batches * batch)``,
    i.e. Blundell et al.'s KL / M weighting expressed per example.
    """

    def __init__(
        self,
        input_size: int,
        lookback: int,
        hidden: int = 32,
        layers: int = 2,
        prior_std: float = 1.0,
        mc_samples: int = 16,
        seed: int = 0,
    ) -> None:
        super().__init__()
        _check_sizes(input_size, lookback)
        if hidden < 1 or layers < 1 or mc_samples < 1:
            raise ValueError("hidden, layers and mc_samples must be >= 1")
        self.input_size = input_size
        self.lookback = lookback
        self.mc_samples = mc_samples
        self.seed = seed
        sizes = [input_size * lookback] + [hidden] * layers + [1]
        self.layers = nn.ModuleList(
            BayesLinear(a, b, prior_std=prior_std) for a, b in itertools.pairwise(sizes)
        )
        self.raw_noise = nn.Parameter(torch.tensor(0.0))

    @property
    def noise_std(self) -> torch.Tensor:
        return nn.functional.softplus(self.raw_noise) + _MIN_SCALE

    def _pass(self, x: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
        h = x.flatten(1)
        last = len(self.layers) - 1
        for i, layer in enumerate(self.layers):
            h = layer(h, sample=True, generator=generator)
            if i < last:
                h = torch.relu(h)
        return h.squeeze(-1)

    def kl(self) -> torch.Tensor:
        total = torch.zeros(())
        for layer in self.layers:
            assert isinstance(layer, BayesLinear)
            total = total + layer.kl()
        return total

    def forward(self, x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        _check_window(x, self.input_size, self.lookback)
        if self.training:
            return self._pass(x, generator)
        gen = generator if generator is not None else torch.Generator().manual_seed(self.seed)
        draws = self._pass(x.repeat(self.mc_samples, 1, 1), gen)
        return draws.view(self.mc_samples, x.shape[0]).mean(0)

    def nll(self, x: torch.Tensor, y: torch.Tensor, num_batches: int = 1) -> torch.Tensor:
        if num_batches < 1:
            raise ValueError("num_batches must be >= 1")
        _check_window(x, self.input_size, self.lookback)
        mean = self._pass(x, None)
        return _gaussian_nll(y, mean, self.noise_std) + self.kl() / (num_batches * x.shape[0])

    def sample(
        self, x: torch.Tensor, n_samples: int, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Predictive draws: weight noise (epistemic) plus observation noise (aleatoric)."""

        _check_n(n_samples)
        _check_window(x, self.input_size, self.lookback)
        means = self._pass(x.repeat(n_samples, 1, 1), generator)
        noise = torch.randn(means.shape, generator=generator, dtype=means.dtype)
        return (means + self.noise_std * noise).view(n_samples, x.shape[0])


# ---------------------------------------------------------------- MC dropout


class MCDropoutForecaster(nn.Module):
    """MLP with dropout that stays on at prediction time (Gal and Ghahramani, 2016).

    Each pass drops a fresh set of units, so repeated passes sample an approximate posterior.
    ``predict_with_uncertainty`` returns the mean of ``n`` passes and the predictive std
    ``sqrt(var(passes) + noise_std^2)``, the paper's sample variance plus inverse precision,
    with the noise level learned through ``nll``.
    """

    def __init__(
        self,
        input_size: int,
        lookback: int,
        hidden: int = 32,
        layers: int = 2,
        dropout: float = 0.1,
        mc_samples: int = 16,
        seed: int = 0,
    ) -> None:
        super().__init__()
        _check_sizes(input_size, lookback)
        if hidden < 1 or layers < 1 or mc_samples < 1:
            raise ValueError("hidden, layers and mc_samples must be >= 1")
        if not 0.0 < dropout < 1.0:
            raise ValueError("dropout must be in (0, 1)")
        self.input_size = input_size
        self.lookback = lookback
        self.dropout = dropout
        self.mc_samples = mc_samples
        self.seed = seed
        sizes = [input_size * lookback] + [hidden] * layers
        self.hidden_layers = nn.ModuleList(nn.Linear(a, b) for a, b in itertools.pairwise(sizes))
        self.head = nn.Linear(hidden, 1)
        self.raw_noise = nn.Parameter(torch.tensor(0.0))

    @property
    def noise_std(self) -> torch.Tensor:
        return nn.functional.softplus(self.raw_noise) + _MIN_SCALE

    def _pass(self, x: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
        h = x.flatten(1)
        for layer in self.hidden_layers:
            h = _mlp_dropout(torch.relu(layer(h)), self.dropout, generator)
        out: torch.Tensor = self.head(h)
        return out.squeeze(-1)

    def _passes(self, x: torch.Tensor, n: int, generator: torch.Generator | None) -> torch.Tensor:
        return self._pass(x.repeat(n, 1, 1), generator).view(n, x.shape[0])

    def forward(self, x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        _check_window(x, self.input_size, self.lookback)
        if self.training:
            return self._pass(x, generator)
        gen = generator if generator is not None else torch.Generator().manual_seed(self.seed)
        return self._passes(x, self.mc_samples, gen).mean(0)

    def nll(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        _check_window(x, self.input_size, self.lookback)
        return _gaussian_nll(y, self._pass(x, None), self.noise_std)

    def sample(
        self, x: torch.Tensor, n_samples: int, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        _check_n(n_samples)
        _check_window(x, self.input_size, self.lookback)
        means = self._passes(x, n_samples, generator)
        noise = torch.randn(means.shape, generator=generator, dtype=means.dtype)
        return means + self.noise_std * noise

    def predict_with_uncertainty(
        self, x: torch.Tensor, n: int = 50, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean and predictive std over ``n`` dropout passes, each shaped ``(batch,)``."""

        if n < 2:
            raise ValueError("n must be >= 2 to estimate a spread")
        _check_window(x, self.input_size, self.lookback)
        passes = self._passes(x, n, generator)
        std = torch.sqrt(passes.var(dim=0) + self.noise_std**2)
        return passes.mean(0), std


# ---------------------------------------------------------------- diffusion


def _beta_schedule(n_steps: int, schedule: Schedule) -> torch.Tensor:
    if schedule == "linear":
        # Ho et al.'s 1e-4..0.02 over 1000 steps, rescaled so short chains still reach noise.
        factor = 1000.0 / n_steps
        return torch.linspace(1e-4 * factor, min(0.02 * factor, 0.999), n_steps)
    # Cosine schedule of Nichol and Dhariwal (2021), offset s = 0.008.
    steps = torch.arange(n_steps + 1, dtype=torch.float64) / n_steps
    alpha_bar = torch.cos((steps + 0.008) / 1.008 * math.pi / 2) ** 2
    betas = 1.0 - alpha_bar[1:] / alpha_bar[:-1]
    return betas.clamp(max=0.999).to(torch.float32)


class DiffusionForecaster(nn.Module):
    """Conditional DDPM over the scalar next value.

    A GRU encodes the window into a context vector; an MLP denoiser takes the noisy value,
    a sinusoidal timestep embedding and the context, and predicts the added noise. ``nll``
    is the epsilon-prediction MSE of Ho et al. (2020): the simplified (reweighted) ELBO, a
    proper training objective but *not* an exact negative log-likelihood. ``sample`` runs the
    reverse chain with the posterior variance ``beta_tilde``. ``forward`` is the mean of
    ``forward_samples`` reverse-chain draws, seeded by ``seed`` unless a generator is given,
    so it is deterministic; it is differentiable but costly, so train on ``nll``.
    """

    betas: torch.Tensor
    alphas: torch.Tensor
    alpha_bars: torch.Tensor
    freqs: torch.Tensor

    def __init__(
        self,
        input_size: int,
        lookback: int,
        hidden: int = 32,
        n_steps: int = 50,
        schedule: Schedule = "cosine",
        time_dim: int = 16,
        forward_samples: int = 16,
        seed: int = 0,
    ) -> None:
        super().__init__()
        _check_sizes(input_size, lookback)
        if hidden < 1 or n_steps < 2 or forward_samples < 1:
            raise ValueError("hidden and forward_samples must be >= 1 and n_steps >= 2")
        if time_dim < 2 or time_dim % 2:
            raise ValueError("time_dim must be an even number >= 2")
        if schedule not in ("cosine", "linear"):
            raise ValueError("schedule must be 'cosine' or 'linear'")
        self.input_size = input_size
        self.lookback = lookback
        self.n_steps = n_steps
        self.forward_samples = forward_samples
        self.seed = seed
        betas = _beta_schedule(n_steps, schedule)
        alphas = 1.0 - betas
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", torch.cumprod(alphas, dim=0))
        half = time_dim // 2
        self.register_buffer("freqs", torch.exp(-math.log(10000.0) * torch.arange(half) / half))
        self.encoder = nn.GRU(input_size, hidden, batch_first=True)
        self.denoiser = nn.Sequential(
            nn.Linear(1 + time_dim + hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def _context(self, x: torch.Tensor) -> torch.Tensor:
        _check_window(x, self.input_size, self.lookback)
        _, h = self.encoder(x)
        ctx: torch.Tensor = h[-1]
        return ctx

    def _eps(self, y_t: torch.Tensor, t: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        args = t.to(ctx.dtype)[:, None] * self.freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
        out: torch.Tensor = self.denoiser(torch.cat([y_t[:, None], emb, ctx], dim=1))
        return out.squeeze(-1)

    def nll(
        self, x: torch.Tensor, y: torch.Tensor, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Epsilon-prediction MSE (simplified ELBO), not an exact NLL."""

        ctx = self._context(x)
        t = torch.randint(0, self.n_steps, (y.shape[0],), generator=generator)
        noise = torch.randn(y.shape, generator=generator, dtype=y.dtype)
        a_bar = self.alpha_bars[t]
        y_t = torch.sqrt(a_bar) * y + torch.sqrt(1.0 - a_bar) * noise
        return nn.functional.mse_loss(self._eps(y_t, t, ctx), noise)

    def _reverse(
        self, ctx: torch.Tensor, n_samples: int, generator: torch.Generator | None
    ) -> torch.Tensor:
        batch = ctx.shape[0]
        ctx = ctx.repeat(n_samples, 1)
        y = torch.randn(ctx.shape[0], generator=generator, dtype=ctx.dtype)
        for step in reversed(range(self.n_steps)):
            t = torch.full((ctx.shape[0],), step, dtype=torch.long)
            beta, alpha, a_bar = self.betas[step], self.alphas[step], self.alpha_bars[step]
            eps = self._eps(y, t, ctx)
            y = (y - beta / torch.sqrt(1.0 - a_bar) * eps) / torch.sqrt(alpha)
            if step > 0:
                var = beta * (1.0 - self.alpha_bars[step - 1]) / (1.0 - a_bar)
                z = torch.randn(y.shape, generator=generator, dtype=y.dtype)
                y = y + torch.sqrt(var) * z
        return y.view(n_samples, batch)

    def sample(
        self, x: torch.Tensor, n_samples: int, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        _check_n(n_samples)
        return self._reverse(self._context(x), n_samples, generator)

    def forward(self, x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        gen = generator if generator is not None else torch.Generator().manual_seed(self.seed)
        return self._reverse(self._context(x), self.forward_samples, gen).mean(0)


# ---------------------------------------------------------------- neural ODE


class NeuralODEForecaster(nn.Module):
    """ODE-RNN: the hidden state flows under ``dh/dt = f(h)`` between observations.

    Observations are taken as unit-spaced. Between two of them the state is integrated over one
    unit of time with ``ode_steps`` fixed RK4 steps (no torchdiffeq), then a ``GRUCell`` folds
    in the observation. After the last observation the state flows one more unit to the target
    time and a linear head reads the forecast.
    """

    def __init__(
        self,
        input_size: int,
        lookback: int,
        hidden: int = 32,
        ode_hidden: int = 32,
        ode_steps: int = 4,
    ) -> None:
        super().__init__()
        _check_sizes(input_size, lookback)
        if hidden < 1 or ode_hidden < 1 or ode_steps < 1:
            raise ValueError("hidden, ode_hidden and ode_steps must be >= 1")
        self.input_size = input_size
        self.lookback = lookback
        self.hidden = hidden
        self.ode_steps = ode_steps
        self.field = nn.Sequential(
            nn.Linear(hidden, ode_hidden), nn.Tanh(), nn.Linear(ode_hidden, hidden)
        )
        self.cell = nn.GRUCell(input_size, hidden)
        self.head = nn.Linear(hidden, 1)

    def _f(self, h: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.field(h)
        return out

    def _flow(self, h: torch.Tensor, span: float = 1.0) -> torch.Tensor:
        dt = span / self.ode_steps
        for _ in range(self.ode_steps):
            k1 = self._f(h)
            k2 = self._f(h + 0.5 * dt * k1)
            k3 = self._f(h + 0.5 * dt * k2)
            k4 = self._f(h + dt * k3)
            h = h + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_window(x, self.input_size, self.lookback)
        h = torch.zeros(x.shape[0], self.hidden, dtype=x.dtype)
        for step in range(x.shape[1]):
            if step > 0:
                h = self._flow(h)
            h = self.cell(x[:, step, :], h)
        out: torch.Tensor = self.head(self._flow(h))
        return out.squeeze(-1)


__all__ = [
    "BayesLinear",
    "BayesianMLPForecaster",
    "DeepAR",
    "DiffusionForecaster",
    "MCDropoutForecaster",
    "NeuralODEForecaster",
]
