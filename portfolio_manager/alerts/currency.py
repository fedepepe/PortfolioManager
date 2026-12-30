"""The prices of the watchlist in the currency of its alerts: the listing's prices (in hundredths of a currency, e.g.
pence, converted to the currency) times the daily exchange rate of the Yahoo Finance pair, e.g. USDCHF=X for a USD
listing watched in CHF.

The live prices of a listing are in the currency Yahoo reports for it, which is not always the currency of its daily
closes: when the mapping found the closes in another one (yahoo_currency_fixes), e.g. VDET.SW, labelled CHF, whose
daily history comes from its USD line but whose intraday prices from its CHF line.
"""

import pandas as pd

from portfolio_manager.market_data.history import adjusted_close, listing_currencies, major_currency
from portfolio_manager.storage.queries import query_watchlist, query_yahoo_instruments

# the stored columns the alerts need: the closes and the distributions, for the closes adjusted for distributions
PRICE_COLUMNS = ['close', 'dividend', 'capital_gain']


def history_of(prices: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """The daily history of a listing (PRICE_COLUMNS by date) in stored prices (query_yahoo_prices rows)."""
    return prices.loc[prices['ticker'] == ticker].set_index('date').reindex(columns=PRICE_COLUMNS)


def adjusted_closes(prices: pd.DataFrame, ticker: str) -> pd.Series:
    """The closes of a listing adjusted for distributions (market_data.history.adjusted_close: the earlier closes
    scaled down by each distribution, so that a fund paying them is compared with its past on equal terms), by date;
    the same as its closes without distributions (accumulating funds, exchange rates).
    """
    return adjusted_close(history_of(prices, ticker))


def fx_ticker(currency: str, target: str) -> str:
    """The Yahoo Finance pair converting a currency into another, e.g. USDCHF=X (CHF per USD)."""
    return f'{currency}{target}=X'


def conversion(listing_currency: str, target: str) -> tuple[str | None, float]:
    """How the prices of a listing (its Yahoo currency, e.g. GBp) become prices in the target currency: the pair to
    multiply them by (None in the same currency) and the factor of hundredths (0.01 for pence).
    """
    currency, factor = major_currency(listing_currency)
    return (None if currency == target else fx_ticker(currency, target)), factor


def converted_closes(closes: pd.Series, factor: float, rates: pd.Series | None) -> pd.Series:
    """Daily closes in the target currency: each times the factor and the latest rate on or before its day (days
    before the first rate left out); rates None: in the same currency.
    """
    if rates is None:
        return closes * factor
    rates = rates.dropna().sort_index()
    on_day = rates.reindex(rates.index.union(closes.index)).ffill().reindex(closes.index)
    return (closes * factor * on_day).dropna()


def live_currencies(tickers: list[str]) -> dict[str, str]:
    """Currency of the live (intraday) prices of each listing: as Yahoo reports it, otherwise that of its closes;
    listings without a known currency are left out.
    """
    currencies = listing_currencies(tickers)
    currencies.update(query_yahoo_instruments(tickers)['currency'].dropna().to_dict())
    return currencies


def needed_pairs(ticker: str, currency: str) -> list[str]:
    """The exchange rates an entry of the watchlist needs: of its closes and of its live prices."""
    pairs = [conversion(c[ticker], currency)[0] for c in (listing_currencies([ticker]), live_currencies([ticker]))
             if ticker in c]  # fmt: skip
    return list(dict.fromkeys(p for p in pairs if p is not None))


def watchlist_listings() -> list[str]:
    """The listings of the watchlist and the exchange rates its alerts need, without duplicates."""
    entries = query_watchlist()
    tickers = sorted({ticker for ticker, _ in entries})
    closes, live = listing_currencies(tickers), live_currencies(tickers)
    pairs = [conversion(c[t], cur)[0] for t, cur in entries for c in (closes, live) if t in c]
    return list(dict.fromkeys([t for t, _ in entries] + [p for p in pairs if p is not None]))
