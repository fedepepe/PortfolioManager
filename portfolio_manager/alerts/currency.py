"""The prices of the watchlist in the currency of its alerts: the listing's prices (in hundredths of a currency, e.g.
pence, converted to the currency) times the daily exchange rate of the Yahoo Finance pair, e.g. USDCHF=X for a USD
listing watched in CHF.
"""

import pandas as pd

from portfolio_manager.market_data.history import listing_currencies, major_currency
from portfolio_manager.storage.queries import query_watchlist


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


def watchlist_listings() -> list[str]:
    """The listings of the watchlist and the exchange rates its alerts need, without duplicates."""
    entries = query_watchlist()
    currencies = listing_currencies(sorted({ticker for ticker, _ in entries}))
    pairs = [conversion(currencies[t], c)[0] for t, c in entries if t in currencies]
    return list(dict.fromkeys([t for t, _ in entries] + [p for p in pairs if p is not None]))
