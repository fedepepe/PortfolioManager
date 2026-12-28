"""Today's live price of a listing in given currencies, to show with its closes (e.g. on the instrument chart of the
Portfolio page). Never stored: the daily history holds only completed days (see history.download_history).

The price is the last of Yahoo's 1-minute bars of the listing, in the currency Yahoo reports for it (see
alerts.currency.live_currencies), converted at the live exchange rate, otherwise at the last stored one.
"""

import threading
import time
from datetime import date, datetime

import pandas as pd

from portfolio_manager.alerts.currency import conversion, live_currencies
from portfolio_manager.market_data.yahoo import latest_prices
from portfolio_manager.storage.queries import query_yahoo_prices

KEEP_FOR = 5 * 60  # seconds a downloaded live price is reused

_kept: dict[tuple[str, tuple[str, ...]], tuple[float, dict]] = {}
_lock = threading.Lock()


def live_price(ticker: str, currencies: list[str], download: bool = True) -> dict[str, tuple[float, datetime]]:
    """Today's latest price of a listing in each of the currencies, with its time (the PC's local time, without zone);
    empty outside today's session or if Yahoo has no price; a currency is left out without a rate to convert
    into it. A price downloaded less than KEEP_FOR seconds ago is reused; without download, only such a one is given.
    """
    key = (ticker, tuple(currencies))
    with _lock:
        kept = _kept.get(key)
    if kept is not None and time.monotonic() - kept[0] < KEEP_FOR:
        return kept[1]
    if not download:
        return {}
    prices = live_in_currencies(ticker, currencies)
    with _lock:
        _kept[key] = (time.monotonic(), prices)
    return prices


def live_in_currencies(
    ticker: str, currencies: list[str], today: date | None = None
) -> dict[str, tuple[float, datetime]]:
    """Download today's latest price of a listing (and of the exchange rates it needs) and convert it into each of the
    currencies (see live_price).
    """
    today = today or date.today()  # the PC's local day
    currency = live_currencies([ticker]).get(ticker)
    if currency is None:
        return {}
    conversions = {target: conversion(currency, target) for target in currencies}
    pairs = sorted({pair for pair, _ in conversions.values() if pair is not None})
    prices = latest_prices([ticker, *pairs])
    if ticker not in prices or _local_day(prices[ticker][1]) != today:
        return {}
    price, at = prices[ticker]
    stored = query_yahoo_prices(pairs, columns=['close']) if pairs else pd.DataFrame(columns=['ticker', 'close'])
    result = {}
    for target, (pair, factor) in conversions.items():
        if pair is None:
            rate = 1.0
        elif pair in prices and _local_day(prices[pair][1]) == today:
            rate = prices[pair][0]
        else:  # the last stored rate
            closes = stored.loc[stored['ticker'] == pair, 'close'].dropna()
            if closes.empty:
                continue
            rate = float(closes.iloc[-1])
        result[target] = (price * factor * rate, _local_time(at))
    return result


def _local_day(at) -> date:
    return _local_time(at).date()


def _local_time(at) -> datetime:
    """A time in the PC's local time zone, without zone (Yahoo gives the times of several listings in UTC)."""
    at = pd.Timestamp(at).to_pydatetime()
    return at.astimezone().replace(tzinfo=None) if at.tzinfo is not None else at
