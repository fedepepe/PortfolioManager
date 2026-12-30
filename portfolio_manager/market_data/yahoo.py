"""Yahoo Finance: search, instrument information, price history and the latest intraday prices."""

import time
from enum import Enum
from typing import NamedTuple

import pandas as pd
import requests
import yfinance as yf
from curl_cffi.requests.exceptions import DNSError, HTTPError, Timeout


class YFinInfoCols(Enum):
    """Instrument information fields of Yahoo Finance."""

    symbol = 'symbol'
    currency = 'currency'
    isin = 'isin'
    name_short = 'shortName'
    name_long = 'longName'
    quote_type = 'quoteType'
    exchange = 'exchange'
    market = 'market'
    region = 'region'


class Exchange(NamedTuple):
    """Yahoo Finance exchange: ticker suffix and name."""

    code: str
    name: str | None = None


class Exchanges(Exchange, Enum):
    """Preferred exchanges, in order: an instrument listed on one of them is taken from there (the first one when no
    name tells the listings apart), otherwise from any exchange.
    """

    DE = Exchange('DE', 'Frankfurt')
    L = Exchange('L', 'London')
    MI = Exchange('MI', 'Milan')
    SW = Exchange('SW', 'Switzerland')
    AS = Exchange('AS', 'Amsterdam')
    PA = Exchange('PA', 'Paris')
    BE = Exchange('BE', 'Berlin')
    MU = Exchange('MU', 'Munich')
    DU = Exchange('DU', 'Dusseldorf')
    SG = Exchange('SG', 'Stuttgart')
    XC = Exchange('XC')
    XD = Exchange('XD')


YAHOO_FINANCE_HOST = 'query1.finance.yahoo.com'


REACHABLE_FOR = 60  # seconds a positive reachability check is reused
REACHABLE_TIMEOUT = 3.0  # seconds the reachability check waits for an answer
_reachable_at: float | None = None  # when Yahoo was last found reachable


def is_yahoo_reachable() -> bool:
    """Quick connectivity check, to avoid long retries and timeouts per instrument when working offline. An HTTPS
    request, since a plain TCP connection may be accepted locally (e.g. by a VPN or firewall); any HTTP response
    means the server is reachable. A positive answer is reused for REACHABLE_FOR seconds (an update checks twice).
    """
    global _reachable_at
    if _reachable_at is not None and time.monotonic() - _reachable_at < REACHABLE_FOR:
        return True
    try:
        requests.head(f'https://{YAHOO_FINANCE_HOST}', timeout=REACHABLE_TIMEOUT)
    except requests.RequestException:
        return False
    _reachable_at = time.monotonic()
    return True


def search_ticker(ticker: str) -> yf.search.Search:
    """Yahoo Finance search (any text: ticker, ISIN, name), None if Yahoo cannot be reached."""
    for _ in range(5):
        try:
            return yf.Search(query=ticker, include_research=True)
        except (HTTPError, DNSError, Timeout):
            time.sleep(0.5)


def get_ticker_info(ticker: str) -> yf.Ticker.info:
    """Instrument information of a ticker, None if Yahoo cannot be reached."""
    for _ in range(5):
        try:
            return yf.Ticker(ticker).info
        except (HTTPError, DNSError, Timeout):
            time.sleep(0.5)


def latest_prices(tickers: list[str]) -> dict[str, tuple[float, pd.Timestamp]]:
    """The latest price of each listing and its time (in the time zone of its exchange): the last close of the
    1-minute bars of its latest trading day (Yahoo delays some exchanges by 15 minutes); one download for all.
    Listings without a price are left out.
    """
    if not tickers:
        return {}
    bars = yf.download(
        tickers, period='1d', interval='1m', auto_adjust=False, group_by='ticker', progress=False, threads=False
    )
    return last_prices(bars, tickers)


def last_prices(bars: pd.DataFrame, tickers: list[str]) -> dict[str, tuple[float, pd.Timestamp]]:
    """The last close of each listing in intraday bars (columns: ticker and field, or field only for one listing)."""
    prices = {}
    for ticker in tickers:
        if isinstance(bars.columns, pd.MultiIndex):
            if ticker not in bars.columns.get_level_values(0):
                continue
            close = bars[ticker]['Close']
        else:
            close = bars['Close']
        close = close.dropna()
        if not close.empty:
            prices[ticker] = (float(close.iloc[-1]), close.index[-1])
    return prices
