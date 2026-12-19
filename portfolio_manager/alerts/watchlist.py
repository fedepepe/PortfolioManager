"""The watchlist of the price alerts: adding a listing (with its daily history) and its current bands."""

from datetime import date

import pandas as pd

from portfolio_manager.alerts.rules import WINDOW_MONTHS, window_extremes
from portfolio_manager.market_data.history import refresh_history, refresh_info
from portfolio_manager.storage.queries import (
    add_to_watchlist,
    query_watchlist,
    query_yahoo_instruments,
    query_yahoo_prices,
)


def watch_listing(ticker: str) -> str | None:
    """Bring the daily history of a Yahoo Finance listing up to date and add it to the watchlist; returns an error
    (nothing added) if Yahoo has no such listing.
    """
    ticker = ticker.strip().upper()
    if not ticker:
        return 'Enter a Yahoo Finance ticker'
    if refresh_history(ticker) == 'not found':
        return f'{ticker}: no prices on Yahoo Finance'
    info = query_yahoo_instruments([ticker])
    if info.empty or pd.isna(info['name_short'].iloc[0]):
        refresh_info(ticker)
    add_to_watchlist(ticker)
    return None


def watchlist_bands(day: date) -> pd.DataFrame:
    """One row per listing of the watchlist: name, currency, the last close before the day and its date, and the
    lowest and highest close of each window before the day (empty where the history is shorter than the window).
    """
    tickers = query_watchlist()
    columns = ['ticker', 'name', 'currency', 'last_close', 'last_day']
    columns += [f'{kind}_{months}m' for months in sorted(WINDOW_MONTHS) for kind in ('low', 'high')]
    if not tickers:
        return pd.DataFrame(columns=columns)
    start = (pd.Timestamp(day) - pd.DateOffset(months=max(WINDOW_MONTHS), days=7)).date()
    closes = query_yahoo_prices(tickers, start=start, columns=['close'])
    info = query_yahoo_instruments(tickers)
    rows = []
    for ticker in tickers:
        series = closes.loc[closes['ticker'] == ticker].set_index('date')['close'].dropna()
        earlier = series[series.index < pd.Timestamp(day)]
        row = info.loc[ticker] if ticker in info.index else pd.Series(dtype=object)
        names = [n for n in (row.get('name_short'), row.get('name_long')) if isinstance(n, str) and n]
        values = {
            'ticker': ticker,
            'name': names[0] if names else '',
            'currency': row.get('currency') if isinstance(row.get('currency'), str) else '',
            'last_close': float(earlier.iloc[-1]) if not earlier.empty else None,
            'last_day': earlier.index[-1].date() if not earlier.empty else None,
        }
        for months, (low_day, high_day) in window_extremes(series, day).items():
            values[f'low_{months}m'], values[f'high_{months}m'] = float(series[low_day]), float(series[high_day])
        rows.append(values)
    return pd.DataFrame(rows).reindex(columns=columns)
