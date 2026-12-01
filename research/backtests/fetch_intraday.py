"""Download hourly and minute bars for the strategy matrix (needs internet; not used in tests).

    python research/backtests/fetch_intraday.py --out data/intraday

Writes ``<out>/<1h|1m>/<SYMBOL>.csv`` with ``time,high,low,close`` (UTC, ISO 8601), the same
layout as ``data/ohlc``. Sources are public endpoints with no key:

* crypto: Binance spot klines (BTCUSDT, ETHUSDT): 1h for ~2 years, 1m for ~30 days
* ETFs: Yahoo chart API: 1h for ~730 days, 1m for the last ~29 days (Yahoo's limits)

Research data only. The bot's own market data still comes through its adapters.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

CRYPTO = {"BTC-USD": "BTCUSDT", "ETH-USD": "ETHUSDT"}
ETFS = ("SPY", "QQQ", "XLK", "XLE", "GLD", "SPUS", "HLAL", "AAAU", "UMMA")
UA = {"User-Agent": "Mozilla/5.0 (research script)"}


def _get(url: str) -> object:
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read())
        except Exception:  # network hiccup: back off and retry
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def _iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=UTC).isoformat()


def _write(path: Path, rows: dict[int, tuple[float, float, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        out = csv.writer(handle)
        out.writerow(["time", "high", "low", "close"])
        for ms in sorted(rows):
            out.writerow([_iso(ms), *rows[ms]])
    print(f"{path}: {len(rows)} bars")


def binance(pair: str, interval: str, days: int) -> dict[int, tuple[float, float, float]]:
    step = {"1m": 60_000, "1h": 3_600_000}[interval]
    end = int(time.time() * 1000)
    start = end - days * 86_400_000
    rows: dict[int, tuple[float, float, float]] = {}
    while start < end:
        url = (
            "https://api.binance.com/api/v3/klines"
            f"?symbol={pair}&interval={interval}&startTime={start}&limit=1000"
        )
        batch = _get(url)
        assert isinstance(batch, list)
        if not batch:
            break
        for k in batch:
            if int(k[6]) < end:  # closed bars only
                rows[int(k[0])] = (float(k[2]), float(k[3]), float(k[4]))
        start = int(batch[-1][0]) + step
        time.sleep(0.1)
    return rows


def yahoo(symbol: str, interval: str, days: int) -> dict[int, tuple[float, float, float]]:
    chunk = 7 if interval == "1m" else days  # Yahoo serves 1m in windows of <= 8 days
    end = int(time.time())
    start = end - days * 86_400
    rows: dict[int, tuple[float, float, float]] = {}
    while start < end:
        stop = min(end, start + chunk * 86_400)
        url = (
            f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
            f"?interval={interval}&period1={start}&period2={stop}"
        )
        data = _get(url)
        assert isinstance(data, dict)
        result = (data.get("chart") or {}).get("result") or []
        if result and result[0].get("timestamp"):
            q = result[0]["indicators"]["quote"][0]
            for ts, h, lo, c in zip(
                result[0]["timestamp"], q["high"], q["low"], q["close"], strict=True
            ):
                if None not in (h, lo, c):
                    rows[int(ts) * 1000] = (float(h), float(lo), float(c))
        start = stop
        time.sleep(0.3)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("data/intraday"))
    args = parser.parse_args(argv)
    for sym, pair in CRYPTO.items():
        _write(args.out / "1h" / f"{sym}.csv", binance(pair, "1h", 730))
        _write(args.out / "1m" / f"{sym}.csv", binance(pair, "1m", 30))
    for sym in ETFS:
        _write(args.out / "1h" / f"{sym}.csv", yahoo(sym, "1h", 729))
        _write(args.out / "1m" / f"{sym}.csv", yahoo(sym, "1m", 29))
    return 0


if __name__ == "__main__":
    sys.exit(main())
