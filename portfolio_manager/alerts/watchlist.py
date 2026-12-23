"""The watchlist of the price alerts: adding a listing (with its daily history), its current bands, and the
instruments of the portfolios that can be added.
"""

import logging
from datetime import date

import pandas as pd

from portfolio_manager.alerts.rules import WINDOW_MONTHS, window_extremes
from portfolio_manager.backtest.workflows import load_backtest_data
from portfolio_manager.brokers.base import broker_adapter
from portfolio_manager.config.accounts import Account, list_accounts
from portfolio_manager.market_data.history import refresh_history, refresh_info
from portfolio_manager.storage.queries import (
    add_to_watchlist,
    query_watchlist,
    query_yahoo_instruments,
    query_yahoo_prices,
)

logger = logging.getLogger(__name__)

# columns of the instruments of the portfolios (portfolio_instruments)
PORTFOLIO_COLUMNS = ['ticker', 'symbol', 'name', 'held_in', 'formerly_in']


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


def held_instruments(account: Account) -> set:
    """The instruments the account holds, from its saved backtest (its last day); empty without one."""
    try:
        units = load_backtest_data(name=account.name, fields=['units']).units
    except Exception:  # no backtest saved yet (the account was never updated)
        return set()
    last = units.iloc[-1] if not units.empty else pd.Series(dtype=float)
    return {instrument for instrument, value in last.items() if instrument != 'Cash' and abs(value) > 1e-9}


def portfolio_instruments() -> pd.DataFrame:
    """The instruments ever traded in the connected accounts, one row per Yahoo Finance listing (instruments without
    one: one row per ISIN, ticker empty): symbol, name, the accounts holding it and those that held it; the held ones
    first, then by symbol.
    """
    rows: dict[str, dict] = {}
    for account in list_accounts():
        if account.currency is None:  # not connected: no records yet
            continue
        adapter = broker_adapter(account)
        try:
            details = adapter.instruments(account)
            listings = adapter.yahoo_listings(account)
        except Exception:  # e.g. records not downloaded yet: the account is left out
            logger.exception('Instruments of %s not read', account.name)
            continue
        held = held_instruments(account)
        for instrument, detail in details.iterrows():
            ticker = listings.get(instrument) or ''
            symbol = _text(detail.get('symbol')) or _text(detail.get('isin'))
            row = rows.setdefault(  # without a listing: one row per ISIN (or symbol)
                ticker or f'isin:{_text(detail.get("isin")) or symbol}',
                {
                    'ticker': ticker,
                    'symbol': symbol,
                    'name': _text(detail.get('name')),
                    'held_in': [],
                    'formerly_in': [],
                },
            )
            row['held_in' if instrument in held else 'formerly_in'].append(account.name)
    table = pd.DataFrame(list(rows.values()), columns=PORTFOLIO_COLUMNS)
    if table.empty:
        return table
    table['formerly_in'] = [
        [a for a in formerly if a not in held_in]
        for formerly, held_in in zip(table['formerly_in'], table['held_in'], strict=True)
    ]
    table['_order'] = table['held_in'].map(len) == 0
    return table.sort_values(['_order', 'symbol']).drop(columns='_order').reset_index(drop=True)


def _text(value) -> str:
    return value if isinstance(value, str) else ''
