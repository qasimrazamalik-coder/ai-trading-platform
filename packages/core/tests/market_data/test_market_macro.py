import json
from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

import pytest

from quant_os_core.market_data.macro import (
    MACRO_STARTER_SET,
    CoinGeckoSpot,
    FredSeries,
    MacroDataError,
    MacroPoint,
    WorldBankIndicator,
    align_macro_to_bars,
    yield_curve_regime,
)

KEY = "abcdef0123456789abcdef0123456789"


class FakeFetch:
    """Records every request and replays canned JSON bodies in order."""

    def __init__(self, *bodies: Any) -> None:
        self.bodies = list(bodies)
        self.urls: list[str] = []
        self.headers: list[dict[str, str]] = []

    def __call__(self, url: str, headers: Mapping[str, str]) -> bytes:
        self.urls.append(url)
        self.headers.append(dict(headers))
        body = self.bodies.pop(0)
        return body if isinstance(body, bytes) else json.dumps(body).encode()


def _boom(url: str, headers: Mapping[str, str]) -> bytes:
    raise OSError(f"HTTP 500 for {url} headers={dict(headers)}")


# --- FRED -------------------------------------------------------------------------------


def test_fred_observations_url_key_from_env_and_missing_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QUANT_OS_FRED_API_KEY", KEY)
    fake = FakeFetch(
        {
            "observations": [
                {"date": "2026-01-02", "value": "4.18"},
                {"date": "2026-01-05", "value": "."},
            ]
        }
    )
    points = FredSeries(fetch=fake).observations("DGS10", date(2026, 1, 1), date(2026, 1, 31))
    assert points == [
        MacroPoint(date(2026, 1, 2), Decimal("4.18")),
        MacroPoint(date(2026, 1, 5), None),
    ]
    url = fake.urls[0]
    assert url.startswith("https://api.stlouisfed.org/fred/series/observations?")
    assert "series_id=DGS10" in url and "file_type=json" in url
    assert "observation_start=2026-01-01" in url and "observation_end=2026-01-31" in url
    assert f"api_key={KEY}" in url
    assert fake.headers[0] == {}


def test_fred_explicit_key_wins_and_repr_hides_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUANT_OS_FRED_API_KEY", "fromenv")
    fake = FakeFetch({"observations": None})
    fred = FredSeries(KEY, fetch=fake)
    assert fred.observations("T10Y2Y", date(2026, 1, 1), date(2026, 1, 1)) == []
    assert f"api_key={KEY}" in fake.urls[0]
    assert KEY not in repr(fred)


def test_fred_missing_key_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QUANT_OS_FRED_API_KEY", raising=False)
    with pytest.raises(ValueError, match="QUANT_OS_FRED_API_KEY"):
        FredSeries()
    monkeypatch.setenv("CUSTOM_FRED", "")
    with pytest.raises(ValueError, match="CUSTOM_FRED"):
        FredSeries(key_env="CUSTOM_FRED")


def test_fred_rejects_malformed_key() -> None:
    with pytest.raises(ValueError, match="unexpected characters"):
        FredSeries("bad key&x=1")


@pytest.mark.parametrize("series_id", ["dgs10", "DGS10&api_key=x", "", "DGS 10"])
def test_fred_rejects_bad_series_id(series_id: str) -> None:
    fred = FredSeries(KEY, fetch=FakeFetch())
    with pytest.raises(ValueError, match="series ids"):
        fred.observations(series_id, date(2026, 1, 1), date(2026, 1, 2))
    with pytest.raises(ValueError, match="series ids"):
        fred.series_info(series_id)


def test_fred_rejects_reversed_dates() -> None:
    with pytest.raises(ValueError, match="start must be"):
        FredSeries(KEY, fetch=FakeFetch()).observations("DGS2", date(2026, 2, 1), date(2026, 1, 1))


def test_fred_redacts_key_from_fetch_errors() -> None:
    with pytest.raises(MacroDataError) as caught:
        FredSeries(KEY, fetch=_boom).observations("DGS10", date(2026, 1, 1), date(2026, 1, 2))
    assert KEY not in str(caught.value) and "***" in str(caught.value)
    assert caught.value.__context__ is None and caught.value.__cause__ is None


def test_fred_redacts_key_from_api_error_and_rejects_odd_payloads() -> None:
    fake = FakeFetch({"error_code": 400, "error_message": f"Bad key {KEY}"}, [1, 2])
    fred = FredSeries(KEY, fetch=fake)
    with pytest.raises(MacroDataError) as caught:
        fred.observations("DGS10", date(2026, 1, 1), date(2026, 1, 2))
    assert KEY not in str(caught.value) and "Bad key ***" in str(caught.value)
    with pytest.raises(MacroDataError, match="FRED error"):
        fred.series_info("DGS10")


def test_fred_invalid_json_is_wrapped() -> None:
    with pytest.raises(MacroDataError, match="FRED request failed"):
        FredSeries(KEY, fetch=FakeFetch(b"<html>")).series_info("UNRATE")


def test_fred_series_info_parses_metadata() -> None:
    fake = FakeFetch(
        {
            "seriess": [
                {
                    "id": "UNRATE",
                    "title": "Unemployment Rate",
                    "frequency": "Monthly",
                    "units": "Percent",
                    "seasonal_adjustment": "Seasonally Adjusted",
                    "last_updated": "2026-11-07 07:47:01-06",
                    "observation_start": "1948-01-01",
                    "observation_end": "2026-10-01",
                }
            ]
        },
        {"seriess": []},
    )
    fred = FredSeries(KEY, fetch=fake)
    info = fred.series_info("UNRATE")
    assert info.title == "Unemployment Rate" and info.frequency == "Monthly"
    assert info.observation_start == date(1948, 1, 1)
    assert info.observation_end == date(2026, 10, 1)
    assert "/fred/series?" in fake.urls[0] and "series_id=UNRATE" in fake.urls[0]
    with pytest.raises(MacroDataError, match="no metadata"):
        fred.series_info("UNRATE")


def test_macro_starter_set_is_complete_and_read_only() -> None:
    expected = {
        "DGS10",
        "DGS2",
        "T10Y2Y",
        "FEDFUNDS",
        "CPIAUCSL",
        "UNRATE",
        "VIXCLS",
        "DTWEXBGS",
        "BAMLH0A0HYM2",
    }
    assert set(MACRO_STARTER_SET) == expected
    assert all(description for description in MACRO_STARTER_SET.values())
    with pytest.raises(TypeError):
        MACRO_STARTER_SET["X"] = "y"  # type: ignore[index]


# --- World Bank -------------------------------------------------------------------------


def test_world_bank_paginates_and_keeps_nulls() -> None:
    fake = FakeFetch(
        [
            {"page": 1, "pages": 2, "per_page": 2, "total": 3},
            [{"date": "2023", "value": 2.9}, {"date": "2022", "value": None}],
        ],
        [
            {"page": 2, "pages": 2, "per_page": 2, "total": 3},
            [{"date": "2021", "value": 6.1}],
        ],
    )
    points = WorldBankIndicator(fetch=fake, per_page=2).values(
        "usa", "NY.GDP.MKTP.KD.ZG", 2021, 2023
    )
    assert points == [
        MacroPoint(date(2021, 12, 31), Decimal("6.1")),
        MacroPoint(date(2022, 12, 31), None),
        MacroPoint(date(2023, 12, 31), Decimal("2.9")),
    ]
    assert "/country/USA/indicator/NY.GDP.MKTP.KD.ZG?" in fake.urls[0]
    assert "format=json" in fake.urls[0] and "date=2021%3A2023" in fake.urls[0]
    assert "page=1" in fake.urls[0] and "page=2" in fake.urls[1]


def test_world_bank_empty_data_page() -> None:
    fake = FakeFetch([{"page": 1, "pages": 0}, None])
    assert WorldBankIndicator(fetch=fake).values("PAK", "SP.POP.TOTL", 2020, 2020) == []


def test_world_bank_error_payloads() -> None:
    error = [{"message": [{"id": "120", "key": "Invalid value", "value": "bad"}]}]
    with pytest.raises(MacroDataError, match="World Bank error"):
        WorldBankIndicator(fetch=FakeFetch(error)).values("USA", "XX.BAD", 2020, 2021)
    with pytest.raises(MacroDataError, match="World Bank error"):
        WorldBankIndicator(fetch=FakeFetch({"oops": 1})).values("USA", "XX.BAD", 2020, 2021)
    with pytest.raises(MacroDataError, match="World Bank request failed"):
        WorldBankIndicator(fetch=_boom).values("USA", "XX.BAD", 2020, 2021)


@pytest.mark.parametrize(
    ("country", "indicator", "start", "end", "message"),
    [
        ("US", "NY.GDP.MKTP.KD.ZG", 2020, 2021, "three-letter"),
        ("USA/../x", "NY.GDP.MKTP.KD.ZG", 2020, 2021, "three-letter"),
        ("USA", "NY GDP?x=1", 2020, 2021, "indicator"),
        ("USA", "NY.GDP.MKTP.KD.ZG", 2022, 2021, "start_year"),
    ],
)
def test_world_bank_validates_inputs(
    country: str, indicator: str, start: int, end: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        WorldBankIndicator(fetch=FakeFetch()).values(country, indicator, start, end)


# --- CoinGecko --------------------------------------------------------------------------


def test_coingecko_simple_price_decimal_and_no_header_without_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("QUANT_OS_COINGECKO_API_KEY", raising=False)
    fake = FakeFetch({"bitcoin": {"usd": 67187.33912}, "ethereum": {"usd": 3521}})
    spot = CoinGeckoSpot(fetch=fake)
    prices = spot.simple_price(["bitcoin", "ethereum", "solana"])
    assert prices == {"bitcoin": Decimal("67187.33912"), "ethereum": Decimal("3521")}
    assert all(isinstance(p, Decimal) for p in prices.values())
    assert fake.headers[0] == {}
    assert "/simple/price?" in fake.urls[0]
    assert "ids=bitcoin%2Cethereum%2Csolana" in fake.urls[0] and "vs_currencies=usd" in fake.urls[0]
    assert repr(spot).endswith("api_key=None)")


def test_coingecko_demo_header_only_when_key_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUANT_OS_COINGECKO_API_KEY", "CG-demo123")
    fake = FakeFetch({"bitcoin": {"eur": 60000}})
    spot = CoinGeckoSpot(fetch=fake)
    assert spot.simple_price(["bitcoin"], vs="eur") == {"bitcoin": Decimal("60000")}
    assert fake.headers[0] == {"x-cg-demo-api-key": "CG-demo123"}
    assert "CG-demo123" not in fake.urls[0] and "CG-demo123" not in repr(spot)


def test_coingecko_redacts_key_from_errors() -> None:
    with pytest.raises(MacroDataError) as caught:
        CoinGeckoSpot("CG-secret", fetch=_boom).simple_price(["bitcoin"])
    assert "CG-secret" not in str(caught.value)


def test_coingecko_market_chart_close_only_utc_bars_with_volumes() -> None:
    payload = {
        "prices": [
            [1767225600000, 87000.5],
            [1767229200000, 0],
            [1767232800000, None],
            [1767236400000, 87500.25],
        ],
        "market_caps": [],
        "total_volumes": [[1767225600000, 1.5e10]],
    }
    fake = FakeFetch(payload, payload)
    spot = CoinGeckoSpot(fetch=fake, key_env="UNSET_TEST_ENV_VAR")
    bars, volumes = spot.market_chart_with_volumes("bitcoin", "usd", 2)
    assert [b.time for b in bars] == [
        datetime(2026, 1, 1, tzinfo=UTC),
        datetime(2026, 1, 1, 3, tzinfo=UTC),
    ]
    assert all(b.time.tzinfo is UTC for b in bars)
    assert bars[0].high == bars[0].low == bars[0].close == Decimal("87000.5")
    assert all(isinstance(b.close, Decimal) for b in bars)
    assert volumes == [Decimal("1.5E+10"), None]
    assert "/coins/bitcoin/market_chart?" in fake.urls[0] and "days=2" in fake.urls[0]
    assert spot.market_chart("bitcoin", "usd", 2) == bars


def test_coingecko_market_chart_empty_payload() -> None:
    spot = CoinGeckoSpot(fetch=FakeFetch({}), key_env="UNSET_TEST_ENV_VAR")
    assert spot.market_chart_with_volumes("bitcoin") == ([], [])


def test_coingecko_ohlc_bars() -> None:
    fake = FakeFetch([[1767225600000, 100.0, 110.5, 95.25, 105.75]])
    bars = CoinGeckoSpot(fetch=fake, key_env="UNSET_TEST_ENV_VAR").ohlc("ethereum", "usd", 7)
    assert len(bars) == 1
    bar = bars[0]
    assert bar.time == datetime(2026, 1, 1, tzinfo=UTC) and bar.time.tzinfo is UTC
    assert (bar.high, bar.low, bar.close) == (Decimal("110.5"), Decimal("95.25"), Decimal("105.75"))
    assert "/coins/ethereum/ohlc?" in fake.urls[0] and "days=7" in fake.urls[0]


def test_coingecko_validates_inputs() -> None:
    spot = CoinGeckoSpot(fetch=FakeFetch(), key_env="UNSET_TEST_ENV_VAR")
    with pytest.raises(ValueError, match="non-empty"):
        spot.simple_price([])
    with pytest.raises(ValueError, match="non-empty"):
        spot.simple_price("bitcoin")
    with pytest.raises(ValueError, match="slugs"):
        spot.simple_price(["Bitcoin"])
    with pytest.raises(ValueError, match="currency code"):
        spot.simple_price(["bitcoin"], vs="USD")
    with pytest.raises(ValueError, match="between 1 and 365"):
        spot.market_chart("bitcoin", "usd", 0)
    with pytest.raises(ValueError, match="between 1 and 365"):
        spot.market_chart("bitcoin", "usd", 366)
    with pytest.raises(ValueError, match="slugs"):
        spot.market_chart("../admin", "usd", 1)
    with pytest.raises(ValueError, match="one of"):
        spot.ohlc("bitcoin", "usd", 2)
    with pytest.raises(ValueError, match="unexpected characters"):
        CoinGeckoSpot("bad key")


# --- alignment and regimes --------------------------------------------------------------


def test_align_macro_to_bars_no_look_ahead_and_forward_fill() -> None:
    points = [
        MacroPoint(date(2026, 1, 5), Decimal("4.00")),
        MacroPoint(date(2026, 1, 2), Decimal("3.90")),  # unsorted on purpose
        MacroPoint(date(2026, 1, 6), None),  # missing: keeps the previous value
        MacroPoint(date(2026, 1, 8), Decimal("4.20")),
    ]
    bars = [
        datetime(2026, 1, 2, 23, tzinfo=UTC),  # 01-02 value not published until 01-03
        datetime(2026, 1, 3, 0, tzinfo=UTC),
        datetime(2026, 1, 5, 12, tzinfo=UTC),  # 01-05 value not yet usable
        datetime(2026, 1, 6, 9, tzinfo=UTC),
        datetime(2026, 1, 7, 9, tzinfo=UTC),  # 01-06 is missing -> forward-fill 4.00
        datetime(2026, 1, 9, 0, tzinfo=UTC),
    ]
    assert align_macro_to_bars(points, bars) == [
        None,
        Decimal("3.90"),
        Decimal("3.90"),
        Decimal("4.00"),
        Decimal("4.00"),
        Decimal("4.20"),
    ]
    # Lag 0 makes a value usable on its own date; lag 3 delays everything further.
    assert align_macro_to_bars(points, bars[:1], publication_lag_days=0) == [Decimal("3.90")]
    assert align_macro_to_bars(points, bars, publication_lag_days=3)[:3] == [
        None,
        None,
        Decimal("3.90"),  # 01-02 + 3 days = 01-05
    ]


def test_align_uses_utc_date_of_aware_bars() -> None:
    points = [MacroPoint(date(2026, 1, 2), Decimal("1"))]
    # 2026-01-03 01:00 at UTC+5 is still 2026-01-02 in UTC: not yet published.
    plus5 = timezone(timedelta(hours=5))
    assert align_macro_to_bars(points, [datetime(2026, 1, 3, 1, tzinfo=plus5)]) == [None]
    assert align_macro_to_bars([], [datetime(2026, 1, 3, tzinfo=UTC)]) == [None]


def test_align_validates_inputs() -> None:
    with pytest.raises(ValueError, match="publication_lag_days"):
        align_macro_to_bars([], [], publication_lag_days=-1)
    with pytest.raises(ValueError, match="timezone-aware"):
        align_macro_to_bars([], [datetime(2026, 1, 1)])


def test_yield_curve_regime_labels() -> None:
    dgs10 = [Decimal("4.00"), Decimal("4.00"), Decimal("4.00"), Decimal("4.49"), None]
    dgs2 = [Decimal("4.50"), Decimal("4.00"), Decimal("3.50"), Decimal("4.00"), Decimal("4")]
    assert yield_curve_regime(dgs10, dgs2) == ["inverted", "flat", "normal", "flat", "unknown"]
    with pytest.raises(ValueError, match="same length"):
        yield_curve_regime([Decimal("1")], [])
