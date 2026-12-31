"""The watchlist of the price alerts: adding a listing (with its daily history), its current bands, and the
instruments of the portfolios that can be added.
"""

import logging
from datetime import date

import pandas as pd

from portfolio_manager.alerts.currency import PRICE_COLUMNS, conversion, converted_closes, needed_pairs
from portfolio_manager.alerts.rules import WINDOW_MONTHS, window_extremes
from portfolio_manager.backtest.workflows import load_backtest_data
from portfolio_manager.brokers.base import broker_adapter
from portfolio_manager.config.accounts import Account, list_accounts
from portfolio_manager.market_data.history import (
    adjusted_close,
    listing_currencies,
    major_currency,
    refresh_history,
    refresh_info,
)
from portfolio_manager.storage.queries import (
    add_to_watchlist,
    query_watchlist,
    query_yahoo_instruments,
    query_yahoo_prices,
)

logger = logging.getLogger(__name__)

# columns of the instruments of the portfolios (portfolio_instruments)
PORTFOLIO_COLUMNS = ['ticker', 'symbol', 'name', 'held_in', 'formerly_in', 'currencies']


def watch_listing(ticker: str, currency: str | None = None) -> str | None:
    """Bring the daily history of a Yahoo Finance listing up to date (and of the exchange rate its alerts need) and
    watch it in a currency (None: its own); returns an error (nothing added) if Yahoo has no such listing or its
    currency is unknown.
    """
    ticker = ticker.strip().upper()
    if not ticker:
        return 'Enter a Yahoo Finance ticker'
    if refresh_history(ticker) == 'not found':
        return f'{ticker}: no prices on Yahoo Finance'
    info = query_yahoo_instruments([ticker])
    if info.empty or pd.isna(info['name_short'].iloc[0]) or pd.isna(info['currency'].iloc[0]):
        refresh_info(ticker)
    listing_currency = listing_currencies([ticker]).get(ticker)
    if listing_currency is None:
        return f'{ticker}: its currency is not known on Yahoo Finance'
    currency = currency or major_currency(listing_currency)[0]
    for pair in needed_pairs(ticker, currency):  # of its closes and of its live prices
        if refresh_history(pair) == 'not found':
            return f'{ticker}: no exchange rate {pair} on Yahoo Finance'
    add_to_watchlist(ticker, currency)
    return None


def watchlist_bands(day: date) -> pd.DataFrame:
    """One row per entry of the watchlist (listing and currency of its alerts): name, the listing's currency, the last
    close before the day and its date, and the lowest and highest close of each window before the day, adjusted for
    distributions (see alerts.currency.adjusted_closes; the last close is the actual one), all in the currency of the
    alerts (empty where the history is shorter than the window).
    """
    entries = query_watchlist()
    columns = ['ticker', 'currency', 'name', 'listing_currency', 'last_close', 'last_day']
    columns += [f'{kind}_{months}m' for months in sorted(WINDOW_MONTHS) for kind in ('low', 'high')]
    if not entries:
        return pd.DataFrame(columns=columns)
    tickers = sorted({ticker for ticker, _ in entries})
    currencies = listing_currencies(tickers)
    conversions = {(t, c): conversion(currencies[t], c) for t, c in entries if t in currencies}
    pairs = sorted({pair for pair, _ in conversions.values() if pair is not None})
    start = (pd.Timestamp(day) - pd.DateOffset(months=max(WINDOW_MONTHS), days=7)).date()
    closes = query_yahoo_prices(tickers + pairs, start=start, columns=PRICE_COLUMNS)
    info = query_yahoo_instruments(tickers)
    # the history of each listing and pair up to the day before (split once: the closes adjusted up to then)
    histories = {
        t: history.set_index('date').reindex(columns=PRICE_COLUMNS)
        for t, history in closes[closes['date'] < pd.Timestamp(day)].groupby('ticker', sort=False)
    }
    no_history = pd.DataFrame(columns=PRICE_COLUMNS, index=pd.DatetimeIndex([], name='date'), dtype=float)
    rows = []
    for ticker, currency in entries:
        series = adjusted_close(histories.get(ticker, no_history))
        if (ticker, currency) in conversions:
            pair, factor = conversions[(ticker, currency)]
            rates = histories.get(pair, no_history)['close'] if pair is not None else None
            series = converted_closes(series, factor, rates)
        else:  # currency of the listing unknown: no comparable closes
            series = series.iloc[:0]
        earlier = series[series.index < pd.Timestamp(day)]
        row = info.loc[ticker] if ticker in info.index else pd.Series(dtype=object)
        names = [n for n in (row.get('name_short'), row.get('name_long')) if isinstance(n, str) and n]
        values = {
            'ticker': ticker,
            'currency': currency,
            'name': names[0] if names else '',
            'listing_currency': currencies.get(ticker, ''),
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
    one: one row per ISIN, ticker empty): symbol, name, the accounts holding it and those that held it, and the
    currencies of its alerts (the base currencies of the accounts holding it, otherwise of those that held it); the
    held ones first, then by symbol.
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
                    'held_currencies': [],
                    'formerly_currencies': [],
                },
            )
            status = 'held' if instrument in held else 'formerly'
            row[f'{status}_in'].append(account.name)
            row[f'{status}_currencies'].append(account.currency)
    for row in rows.values():  # the alerts of an instrument: in the base currency of each account holding it
        held_currencies, formerly_currencies = row.pop('held_currencies'), row.pop('formerly_currencies')
        row['currencies'] = sorted(set(held_currencies or formerly_currencies))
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
