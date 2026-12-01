"""Free macro and crypto data adapters: FRED, World Bank and CoinGecko spot prices.

Network access goes through an injectable ``fetch`` callable (see :mod:`free_sources`) so the
adapters can be tested offline. Only the standard library is used. API keys are read from
environment variables (GUARDRAILS rule 18), are never put in ``repr`` output and are redacted
from any error text.

* FRED (St. Louis Fed, free key): https://fred.stlouisfed.org/docs/api/fred/
* World Bank Indicators API (no key): https://datahelpdesk.worldbank.org/knowledgebase/articles/889392
* CoinGecko public/demo API (key optional): https://docs.coingecko.com/v3.0.1/reference/introduction

Spot data only: CoinGecko simple prices and market charts are spot prices, never derivatives.
"""

from __future__ import annotations

import json
import os
import re
import urllib.parse
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from types import MappingProxyType
from typing import Any, Final

from quant_os_core.agents.exits import Bar
from quant_os_core.market_data.free_sources import Fetch, urllib_fetch

MACRO_STARTER_SET: Final[Mapping[str, str]] = MappingProxyType(
    {
        "DGS10": "10-year Treasury constant-maturity yield, percent, daily.",
        "DGS2": "2-year Treasury constant-maturity yield, percent, daily.",
        "T10Y2Y": "10-year minus 2-year Treasury spread, percentage points, daily.",
        "FEDFUNDS": "Effective federal funds rate, percent, monthly.",
        "CPIAUCSL": "CPI for all urban consumers, index 1982-84=100, monthly, SA.",
        "UNRATE": "US civilian unemployment rate, percent, monthly, SA.",
        "VIXCLS": "CBOE VIX implied-volatility index close, daily.",
        "DTWEXBGS": "Nominal broad US dollar index (trade-weighted), daily.",
        "BAMLH0A0HYM2": "ICE BofA US high-yield option-adjusted spread, percent, daily.",
    }
)

# Yield-curve thresholds on the 10y-2y spread, in percentage points.
INVERTED_BELOW: Final = Decimal("0")
FLAT_BELOW: Final = Decimal("0.50")

_SERIES_ID = re.compile(r"^[A-Z0-9_]+$")
_API_KEY = re.compile(r"^[A-Za-z0-9_-]+$")
_ISO3 = re.compile(r"^[A-Za-z]{3}$")
_WB_INDICATOR = re.compile(r"^[A-Za-z0-9_.]+$")
_COIN_ID = re.compile(r"^[a-z0-9-]+$")
_VS_CURRENCY = re.compile(r"^[a-z]{2,10}$")
_OHLC_DAYS: Final = frozenset({1, 7, 14, 30, 90, 180, 365})
_EPOCH: Final = datetime(1970, 1, 1, tzinfo=UTC)


class MacroDataError(RuntimeError):
    """An upstream request failed or returned an unusable payload (secrets redacted)."""


@dataclass(frozen=True, slots=True)
class MacroPoint:
    """One observation; ``value`` is ``None`` when the source marks it missing."""

    date: date
    value: Decimal | None


@dataclass(frozen=True, slots=True)
class FredSeriesInfo:
    id: str
    title: str
    frequency: str
    units: str
    seasonal_adjustment: str
    last_updated: str
    observation_start: date
    observation_end: date


def _redact(text: str, secret: str | None) -> str:
    return text.replace(secret, "***") if secret else text


def _get_json(
    fetch: Fetch, url: str, headers: Mapping[str, str], source: str, secret: str | None
) -> Any:
    failure: str | None = None
    try:
        return json.loads(fetch(url, headers), parse_float=Decimal)
    except Exception as exc:  # re-raised with the secret removed and no chained context
        failure = _redact(f"{type(exc).__name__}: {exc}", secret)
    raise MacroDataError(f"{source} request failed: {failure}")


def _resolve_key(api_key: str | None, key_env: str) -> str | None:
    key = api_key if api_key is not None else os.environ.get(key_env)
    if not key:
        return None
    if not _API_KEY.match(key):
        raise ValueError(f"API key from {key_env} or argument has unexpected characters")
    return key


def _decimal(raw: Any) -> Decimal | None:
    if raw is None or raw in {".", ""}:
        return None
    return Decimal(str(raw))


def _ms_to_utc(ms: Any) -> datetime:
    return _EPOCH + timedelta(milliseconds=int(ms))


class FredSeries:
    """St. Louis Fed FRED series. Needs a free key from ``key_env`` or ``api_key``."""

    __slots__ = ("_api_key", "base_url", "fetch")

    def __init__(
        self,
        api_key: str | None = None,
        *,
        key_env: str = "QUANT_OS_FRED_API_KEY",
        fetch: Fetch = urllib_fetch,
        base_url: str = "https://api.stlouisfed.org/fred",
    ) -> None:
        key = _resolve_key(api_key, key_env)
        if key is None:
            raise ValueError(f"FRED needs an API key: set the {key_env} environment variable")
        self._api_key = key
        self.fetch = fetch
        self.base_url = base_url

    def __repr__(self) -> str:
        return f"FredSeries(base_url={self.base_url!r}, api_key=***)"

    def _get(self, path: str, params: Mapping[str, str]) -> dict[str, Any]:
        query = urllib.parse.urlencode({**params, "api_key": self._api_key, "file_type": "json"})
        payload = _get_json(
            self.fetch, f"{self.base_url}/{path}?{query}", {}, "FRED", self._api_key
        )
        if not isinstance(payload, dict) or "error_message" in payload:
            detail = payload.get("error_message") if isinstance(payload, dict) else payload
            raise MacroDataError(f"FRED error: {_redact(str(detail), self._api_key)}")
        return payload

    def observations(self, series_id: str, start: date, end: date) -> list[MacroPoint]:
        """Observations between ``start`` and ``end`` inclusive; FRED's ``"."`` becomes None."""

        if start > end:
            raise ValueError("start must be on or before end")
        params = {
            "series_id": _check_series(series_id),
            "observation_start": start.strftime("%Y-%m-%d"),
            "observation_end": end.strftime("%Y-%m-%d"),
            "limit": "100000",
        }
        payload = self._get("series/observations", params)
        return [
            MacroPoint(date.fromisoformat(obs["date"]), _decimal(obs.get("value")))
            for obs in payload.get("observations") or []
        ]

    def series_info(self, series_id: str) -> FredSeriesInfo:
        payload = self._get("series", {"series_id": _check_series(series_id)})
        rows = payload.get("seriess") or []
        if not rows:
            raise MacroDataError(f"FRED returned no metadata for {series_id}")
        row = rows[0]
        return FredSeriesInfo(
            id=str(row["id"]),
            title=str(row.get("title", "")),
            frequency=str(row.get("frequency", "")),
            units=str(row.get("units", "")),
            seasonal_adjustment=str(row.get("seasonal_adjustment", "")),
            last_updated=str(row.get("last_updated", "")),
            observation_start=date.fromisoformat(row["observation_start"]),
            observation_end=date.fromisoformat(row["observation_end"]),
        )


def _check_series(series_id: str) -> str:
    if not _SERIES_ID.match(series_id):
        raise ValueError("FRED series ids are upper-case letters, digits or '_', e.g. DGS10")
    return series_id


@dataclass(frozen=True, slots=True)
class WorldBankIndicator:
    """World Bank indicators (no key), e.g. ``NY.GDP.MKTP.KD.ZG`` (real GDP growth, %).

    Annual values are dated at the period end (31 December). They are published months later,
    so pass a large ``publication_lag_days`` (e.g. 180) to :func:`align_macro_to_bars`.
    """

    fetch: Fetch = urllib_fetch
    base_url: str = "https://api.worldbank.org/v2"
    per_page: int = 1000

    def values(
        self, country_iso3: str, indicator: str, start_year: int, end_year: int
    ) -> list[MacroPoint]:
        if not _ISO3.match(country_iso3):
            raise ValueError("country_iso3 must be a three-letter code, e.g. USA")
        if not _WB_INDICATOR.match(indicator):
            raise ValueError("indicator must look like NY.GDP.MKTP.KD.ZG")
        if start_year > end_year:
            raise ValueError("start_year must be on or before end_year")
        points: list[MacroPoint] = []
        page = 1
        while True:
            query = urllib.parse.urlencode(
                {
                    "format": "json",
                    "date": f"{start_year}:{end_year}",
                    "per_page": str(self.per_page),
                    "page": str(page),
                }
            )
            url = f"{self.base_url}/country/{country_iso3.upper()}/indicator/{indicator}?{query}"
            payload = _get_json(self.fetch, url, {}, "World Bank", None)
            # Success is [meta, data]; an error is a one-element [{"message": [...]}] array.
            if not isinstance(payload, list) or len(payload) < 2 or "message" in payload[0]:
                raise MacroDataError(f"World Bank error: {str(payload)[:300]}")
            meta, rows = payload[0], payload[1] or []
            points.extend(
                MacroPoint(date(int(row["date"]), 12, 31), _decimal(row.get("value")))
                for row in rows
            )
            if page >= int(meta.get("pages") or 1):
                return sorted(points, key=lambda p: p.date)
            page += 1


class CoinGeckoSpot:
    """CoinGecko public/demo API for spot crypto prices. The key is optional.

    When a key is set (argument or ``key_env``) it is sent as the ``x-cg-demo-api-key`` header,
    never in the URL. :meth:`market_chart` returns close-only bars (``high == low == close``)
    because the endpoint gives one price per timestamp; use :meth:`ohlc` for real ranges.
    """

    __slots__ = ("_api_key", "base_url", "fetch")

    def __init__(
        self,
        api_key: str | None = None,
        *,
        key_env: str = "QUANT_OS_COINGECKO_API_KEY",
        fetch: Fetch = urllib_fetch,
        base_url: str = "https://api.coingecko.com/api/v3",
    ) -> None:
        self._api_key = _resolve_key(api_key, key_env)
        self.fetch = fetch
        self.base_url = base_url

    def __repr__(self) -> str:
        return (
            f"CoinGeckoSpot(base_url={self.base_url!r}, api_key={'***' if self._api_key else None})"
        )

    def _get(self, path: str, params: Mapping[str, str]) -> Any:
        headers = {"x-cg-demo-api-key": self._api_key} if self._api_key else {}
        url = f"{self.base_url}/{path}?{urllib.parse.urlencode(params)}"
        return _get_json(self.fetch, url, headers, "CoinGecko", self._api_key)

    def simple_price(self, ids: Sequence[str], vs: str = "usd") -> dict[str, Decimal]:
        """Latest spot price per coin id; coins the API does not return are left out."""

        if isinstance(ids, str) or not ids:
            raise ValueError("ids must be a non-empty sequence of CoinGecko ids")
        coins = [_check_coin(i) for i in ids]
        currency = _check_vs(vs)
        payload = self._get("simple/price", {"ids": ",".join(coins), "vs_currencies": currency})
        prices: dict[str, Decimal] = {}
        for coin in coins:
            price = _decimal((payload.get(coin) or {}).get(currency))
            if price is not None:
                prices[coin] = price
        return prices

    def market_chart_with_volumes(
        self, coin_id: str, vs: str = "usd", days: int = 30
    ) -> tuple[list[Bar], list[Decimal | None]]:
        """Close-only bars plus the total volume at each bar's timestamp (None if absent)."""

        if not 1 <= days <= 365:
            raise ValueError("days must be between 1 and 365 on the public/demo API")
        params = {"vs_currency": _check_vs(vs), "days": str(days)}
        payload = self._get(f"coins/{_check_coin(coin_id)}/market_chart", params)
        volume_at = {int(ms): _decimal(v) for ms, v in payload.get("total_volumes") or []}
        bars: list[Bar] = []
        volumes: list[Decimal | None] = []
        for ms, raw in payload.get("prices") or []:
            price = _decimal(raw)
            if price is None or price <= 0:
                continue  # Bar needs a positive price; skip gaps rather than invent one
            bars.append(Bar(time=_ms_to_utc(ms), high=price, low=price, close=price))
            volumes.append(volume_at.get(int(ms)))
        return bars, volumes

    def market_chart(self, coin_id: str, vs: str = "usd", days: int = 30) -> list[Bar]:
        """Close-only bars (OHLC approximated as ``high == low == close``), UTC timestamps."""

        return self.market_chart_with_volumes(coin_id, vs, days)[0]

    def ohlc(self, coin_id: str, vs: str = "usd", days: int = 30) -> list[Bar]:
        """Candles from ``/ohlc``; the open is dropped because :class:`Bar` has no open."""

        if days not in _OHLC_DAYS:
            raise ValueError(f"days must be one of {sorted(_OHLC_DAYS)}")
        params = {"vs_currency": _check_vs(vs), "days": str(days)}
        payload = self._get(f"coins/{_check_coin(coin_id)}/ohlc", params)
        return [
            Bar(
                time=_ms_to_utc(ms),
                high=Decimal(str(high)),
                low=Decimal(str(low)),
                close=Decimal(str(close)),
            )
            for ms, _open, high, low, close in payload
        ]


def _check_coin(coin_id: str) -> str:
    if not _COIN_ID.match(coin_id):
        raise ValueError("CoinGecko ids are lower-case slugs, e.g. bitcoin")
    return coin_id


def _check_vs(vs: str) -> str:
    if not _VS_CURRENCY.match(vs):
        raise ValueError("vs must be a lower-case currency code, e.g. usd")
    return vs


def align_macro_to_bars(
    points: Sequence[MacroPoint],
    bar_times: Sequence[datetime],
    publication_lag_days: int = 1,
) -> list[Decimal | None]:
    """As-of join of macro points onto bar times with no look-ahead.

    A point dated ``d`` is usable from the first bar whose UTC date is ``>= d + lag``; the
    latest usable value is forward-filled. Missing (``None``) observations are skipped, so they
    keep the previous value instead of blanking it. Bars before any usable value get ``None``.
    ``lag`` is a calendar-day approximation of the release delay: FRED daily rates appear the
    next business day (1), CPI around two weeks after the month (use ~45 for the month start).
    """

    if publication_lag_days < 0:
        raise ValueError("publication_lag_days must be >= 0")
    known = sorted((p for p in points if p.value is not None), key=lambda p: p.date)
    dates = [p.date for p in known]
    lag = timedelta(days=publication_lag_days)
    aligned: list[Decimal | None] = []
    for moment in bar_times:
        if moment.tzinfo is None:
            raise ValueError("bar_times must be timezone-aware")
        index = bisect_right(dates, moment.astimezone(UTC).date() - lag) - 1
        aligned.append(known[index].value if index >= 0 else None)
    return aligned


def yield_curve_regime(
    dgs10: Sequence[Decimal | None], dgs2: Sequence[Decimal | None]
) -> list[str]:
    """Label each 10y-2y spread (percentage points).

    * ``"inverted"``: spread < 0 (``INVERTED_BELOW``)
    * ``"flat"``: 0 <= spread < 0.50 (``FLAT_BELOW``)
    * ``"normal"``: spread >= 0.50
    * ``"unknown"``: either yield is missing
    """

    if len(dgs10) != len(dgs2):
        raise ValueError("dgs10 and dgs2 must be the same length")
    labels: list[str] = []
    for long_yield, short_yield in zip(dgs10, dgs2, strict=True):
        if long_yield is None or short_yield is None:
            labels.append("unknown")
            continue
        spread = long_yield - short_yield
        if spread < INVERTED_BELOW:
            labels.append("inverted")
        elif spread < FLAT_BELOW:
            labels.append("flat")
        else:
            labels.append("normal")
    return labels
