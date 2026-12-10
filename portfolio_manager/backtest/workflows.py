"""Data update and backtests of the accounts and their benchmarks."""

import logging
import os
import re
import time
from dataclasses import asdict

import numpy as np
import pandas as pd

from portfolio_manager.analytics.performance import compute_portfolio_performance
from portfolio_manager.backtest.adjusted_prices import get_benchmark_adj_prices, get_portfolio_adj_prices
from portfolio_manager.backtest.engine import backtest_portfolio
from portfolio_manager.backtest.portfolio import PortfolioBacktestData
from portfolio_manager.brokers.degiro.charts import (
    fetch_fx_charts,
    fetch_portfolio_charts,
    load_fx_rates,
    load_portfolio_charts,
)
from portfolio_manager.brokers.degiro.connection import connect_account, get_degiro_connection
from portfolio_manager.brokers.degiro.dividend_fx import dividend_conversions, realized_rates
from portfolio_manager.brokers.degiro.products import (
    adjust_prod_column_labels,
    fetch_portfolio_products_info,
    load_portfolio_products,
)
from portfolio_manager.brokers.degiro.transactions import (
    TxHistFields,
    fetch_account_movements,
    fetch_tx_history,
    load_account_movements,
    load_tx_history,
)
from portfolio_manager.config.account_settings import DEFAULT_BENCHMARKS, Benchmark
from portfolio_manager.config.accounts import Account
from portfolio_manager.config.settings import DATA_DIR
from portfolio_manager.storage import files as fu
from portfolio_manager.storage.queries import query_benchmark
from portfolio_manager.storage.tables import (
    derived_folder,
    has_tables,
    load_attributes,
    load_tables,
    save_tables,
)
from portfolio_manager.utils.dates import reset_time

logger = logging.getLogger(__name__)

BACKTESTS = 'backtests'  # kind of derived result (folder of the Parquet tables)


def _backtest_tables(hist_portfolio_data: PortfolioBacktestData) -> dict[str, pd.DataFrame | pd.Series]:
    return {k: v for k, v in asdict(hist_portfolio_data).items() if isinstance(v, pd.DataFrame | pd.Series)}


def save_backtest_data(hist_portfolio_data: PortfolioBacktestData):
    """Save a backtest: Parquet tables (working copy) and an Excel copy for inspection, with symbols instead of
    product ids as column labels when the backtest has an id-symbol map (file name ending in _visual).
    """
    save_backtest_tables(hist_portfolio_data)
    tables = _backtest_tables(hist_portfolio_data)
    id_symbol_map = hist_portfolio_data.id_symbol_map
    if id_symbol_map is not None:
        tables = {k: v.rename(columns=id_symbol_map) if isinstance(v, pd.DataFrame) else v for k, v in tables.items()}
    file_name = f'{hist_portfolio_data.name}_visual' if id_symbol_map is not None else hist_portfolio_data.name
    fu.save_df_dict_to_excel(df_dict=tables, file_name=file_name, folder_name=DATA_DIR)


def save_backtest_tables(hist_portfolio_data: PortfolioBacktestData, saved_at: float | None = None):
    """Save the Parquet tables of a backtest; saved_at (default: now) is the time the backtest was computed."""
    id_symbol_map = hist_portfolio_data.id_symbol_map
    attributes = {
        'freq': hist_portfolio_data.freq,
        'id_symbol_map': [[k, v] for k, v in id_symbol_map.items()] if id_symbol_map is not None else None,
        'saved_at': saved_at if saved_at is not None else time.time(),
    }
    folder = derived_folder(BACKTESTS, hist_portfolio_data.name)
    save_tables(folder, _backtest_tables(hist_portfolio_data), attributes=attributes)


def load_backtest_data(name: str, fields: list[str] | None = None) -> PortfolioBacktestData:
    """Saved backtest with the given name: all its tables, or only the given fields (the others are None)."""
    folder = derived_folder(BACKTESTS, name)
    if not has_tables(folder):
        return load_backtest_data_excel(name, fields=fields)  # saved before the Parquet tables
    attributes = load_attributes(folder)
    id_symbol_map = attributes.get('id_symbol_map')
    return PortfolioBacktestData(
        name=name,
        freq=attributes.get('freq'),
        id_symbol_map=dict(id_symbol_map) if id_symbol_map is not None else None,
        **load_tables(folder, names=fields),
    )


def backtest_saved_at(name: str) -> float | None:
    """Time the saved backtest was computed, None if there is none."""
    folder = derived_folder(BACKTESTS, name)
    if has_tables(folder):
        return load_attributes(folder)['saved_at']
    excel_file = os.path.join(DATA_DIR, f'{fu.to_file_name(name)}.xlsx')
    return os.path.getmtime(excel_file) if os.path.isfile(excel_file) else None


BACKTEST_SERIES_FIELDS = ['nav', 'cum_time_weighted_return', 'deposits', 'account_costs']


def load_backtest_data_excel(name: str, fields: list[str] | None = None) -> PortfolioBacktestData:
    """Backtest saved as an Excel file (before the Parquet tables)."""
    data_dict = fu.load_df_dict_from_excel(file_name=name, folder_name=DATA_DIR)
    if fields is not None:
        data_dict = {k: v for k, v in data_dict.items() if k in fields}
    # series are saved as one-column sheets: restore them as series
    for field in BACKTEST_SERIES_FIELDS:
        if isinstance(data_dict.get(field), pd.DataFrame) and data_dict[field].shape[1] == 1:
            data_dict[field] = data_dict[field].iloc[:, 0]
    data_dict['name'] = name
    return PortfolioBacktestData(**data_dict)


def update_data(account: Account) -> Account:
    """Download the account information (base currency, currency pairs), transactions, products, cash movements and
    charts of an account from Degiro; returns the account with its currency.
    """
    conn = get_degiro_connection(account=account)
    account = connect_account(account, conn=conn)
    fetch_tx_history(account=account, degiro_conn=conn)
    fetch_portfolio_products_info(account=account, degiro_conn=conn)
    fetch_account_movements(account=account, degiro_conn=conn)
    fetch_portfolio_charts(account=account, degiro_conn=conn)
    fetch_fx_charts(account=account, degiro_conn=conn)
    return account


# descriptions of the Degiro cash movements (in the language of the account: Italian)
DIVIDEND_PATTERN = 'Dividendo|Cedola'  # dividends, coupons (and their taxes)
FX_PATTERN = 'Credito FX|Prelievo FX'  # currency conversions of the cash account
DEPOSIT_PATTERN = 'Deposito|Prelievo'  # deposits and withdrawals
SPLIT_PATTERN = 'FRAZIONAMENTO'  # split adjustment: one movement out (old units), one in (new units)
PRODUCT_CHANGE_PATTERN = 'CAMBIO'  # product change: a sale of the old product and a purchase of the new one
# account costs: interest on cash (paid or received), exchange connection fees, Degiro's former money-market fund (its
# valuation and compensation); in the results as their own column, not an instrument's
ACCOUNT_COST_PATTERN = r'Flatex Interest$|^Interesse|Costi di connessione|Fondo Comune Monetario|Compensazione FCM'
# lines of the statement accounted for elsewhere or not changing the wealth: the trades and their costs (in the
# transactions), the transfers between Degiro and the flatex cash account, flatex interest of zero
ELSEWHERE_PATTERN = (
    r'^(?:Acquisto|Vendita) |costi di transazione|Cash Sweep|Transfer (?:to|from) your Cash Account'
    r'|Trasferisci (?:sul|dal) tuo conto|Flatex Interest Income|Processed Flatex Withdrawal'
)


def backtest_portfolio_account(account: Account) -> PortfolioBacktestData:
    """Backtest of the account from its saved Degiro data (trades, cash movements, prices), saved to its file."""
    prices_df = load_portfolio_charts(account=account)
    tx_hist_df = load_tx_history(account=account)
    movements_df = load_account_movements(account=account)
    warn_unknown_movements(account, movements_df)
    dividends_df = movements_df.loc[movements_df['description'].str.contains(DIVIDEND_PATTERN), :].copy()
    # the currency conversions: those of the trades are in the trades already (base currency); those of the foreign
    # dividends give the rate they were credited at
    fx_lines = movements_df.loc[movements_df['description'].str.contains(FX_PATTERN), :]
    conversions = dividend_conversions(fx_lines, tx_hist_df, account.currency)
    movements_df = movements_df.loc[~movements_df['description'].str.contains(FX_PATTERN), :]
    deposits_df = movements_df.loc[movements_df['description'].str.contains(DEPOSIT_PATTERN), :].copy()
    costs_df = movements_df.loc[movements_df['description'].str.contains(ACCOUNT_COST_PATTERN), :]
    costs_df = costs_df.dropna(subset=['change']).copy()

    products_df = adjust_prod_column_labels(load_portfolio_products(account=account))
    products_df['symbol'] = products_df['symbol'].fillna(products_df['name'])
    curr_foreign_lst = sorted(
        set(products_df['currency'].to_list() + dividends_df['currency'].to_list() + costs_df['currency'].to_list())
    )
    curr_foreign_lst = [c for c in curr_foreign_lst if c != account.currency]
    fx_rates_df = load_fx_rates(curr_foreign_lst=curr_foreign_lst, account=account, index=prices_df.index)

    product_ids = list(set(tx_hist_df[TxHistFields.product_id].to_list()))
    tx_hist_df = tx_hist_df.dropna(subset=['order_type_id'])
    initial_cash_balance = deposits_df.loc[deposits_df.index <= tx_hist_df.index[0], 'change'].sum()

    # trades and dividends of a product replaced by another one are attributed to the new product, then the
    # trades before a split are converted into post-split units
    for id_old, id_new in product_changes(movements_df).items():
        tx_hist_df[TxHistFields.product_id] = tx_hist_df[TxHistFields.product_id].replace(id_old, id_new)
        dividends_df[TxHistFields.product_id] = dividends_df[TxHistFields.product_id].replace(id_old, id_new)
    adjust_tx_for_splits(tx_hist_df, split_multipliers(movements_df))

    # dates without time, from the day before the first trade
    tx_hist_df[TxHistFields.symbol] = products_df.loc[tx_hist_df[TxHistFields.product_id], 'symbol'].to_list()
    tx_hist_df[TxHistFields.symbol] = tx_hist_df[TxHistFields.symbol].fillna(tx_hist_df.product_id)
    tx_hist_df.loc[:, 'Date'] = [reset_time(ts) for ts in tx_hist_df.index]
    dividends_df[TxHistFields.symbol] = products_df.loc[dividends_df[TxHistFields.product_id], 'symbol'].to_list()
    dividends_df[TxHistFields.symbol] = dividends_df[TxHistFields.symbol].fillna(dividends_df.product_id)
    dividends_df.loc[:, 'Date'] = [reset_time(ts) for ts in dividends_df['value_date']]
    deposits_df.loc[:, 'Date'] = [reset_time(ts) for ts in deposits_df['value_date']]
    ts_start = tx_hist_df['Date'].iloc[0] - pd.tseries.offsets.BDay(1)
    prices_df = prices_df.loc[prices_df.index >= ts_start, product_ids].ffill()
    fx_rates_df = fx_rates_df.loc[fx_rates_df.index >= ts_start, :].reindex(prices_df.index).ffill()
    deposits_df = deposits_df.loc[deposits_df.index >= ts_start, :]
    assert all(d in prices_df.index for d in dividends_df['Date'])
    assert all(d in prices_df.index for d in deposits_df['Date'])

    costs_df = _costs_to_base_currency(costs_df, prices_df.index, fx_rates_df, account.currency)
    product_curr = products_df.loc[product_ids, 'currency'].to_list()
    prices_df = _prices_to_base_currency(prices_df, product_ids, product_curr, fx_rates_df, account.currency)
    dividends_df = _dividends_to_base_currency(dividends_df, fx_rates_df, account.currency, conversions)

    backtest_data = backtest_portfolio(
        account=account,
        prices_df=prices_df,
        tx_hist_df=tx_hist_df,
        curr_base=account.currency,
        initial_cash_balance=initial_cash_balance,
        div_hist_df=dividends_df,
        fx_rates_df=fx_rates_df,
        dep_hist_df=deposits_df,
        cost_hist_df=costs_df,
        # adjusted closing prices from Yahoo Finance (or the database when offline), labelled by product id
        close_adj_df=get_portfolio_adj_prices(account=account).prices,
        id_symbol_map=dict(zip(product_ids, products_df.loc[product_ids, 'symbol'].to_list(), strict=True)),
    )
    save_backtest_data(hist_portfolio_data=backtest_data)
    return backtest_data


def split_multipliers(movements_df: pd.DataFrame) -> pd.DataFrame:
    """Unit multiplier of each split, by date (index) and product: e.g. 36 units becoming 900 gives 25."""
    splits_df = movements_df[movements_df['description'].str.contains(SPLIT_PATTERN)].copy()
    splits_df['mult'] = [int(re.search(r'\d+', s).group()) for s in splits_df['description']]
    # the units leaving the account (negative change) multiply, the units entering divide
    splits_df['mult'] = splits_df['mult'].where(splits_df['change'] < 0, 1.0 / splits_df['mult'])
    return splits_df.groupby([splits_df.index.name, 'product_id'])['mult'].prod().reset_index(level=1)


def adjust_tx_for_splits(tx_hist_df: pd.DataFrame, splits_df: pd.DataFrame):
    """Converts the trades before each split into post-split units and prices (in place)."""
    for ts, prod_id, mult in zip(splits_df.index, splits_df['product_id'], splits_df['mult'], strict=True):
        mask = (tx_hist_df.index <= ts) & (tx_hist_df['product_id'] == prod_id)
        tx_hist_df.loc[mask, TxHistFields.quantity] = tx_hist_df.loc[mask, TxHistFields.quantity].mul(mult)
        tx_hist_df.loc[mask, TxHistFields.price] = tx_hist_df.loc[mask, TxHistFields.price].div(mult)


def product_changes(movements_df: pd.DataFrame) -> dict:
    """Old product id -> new product id, from the sale and purchase movements of each product change."""
    changes_df = movements_df[movements_df['description'].str.contains(PRODUCT_CHANGE_PATTERN)].copy()
    changes_df = changes_df.set_index('value_date')
    changes_df['product'] = [re.search(r'\d+(.*?)@', s).group(1) for s in changes_df['description']]
    changes = {}
    for _, change in changes_df.groupby([changes_df.index.name, 'product']):
        id_old = change.loc[change['description'].str.contains('Vendita'), 'product_id'].iloc[0]
        id_new = change.loc[change['description'].str.contains('Acquisto'), 'product_id'].iloc[0]
        changes[id_old] = id_new
    return changes


def _prices_to_base_currency(
    prices_df: pd.DataFrame, product_ids: list, product_curr: list, fx_rates_df: pd.DataFrame, base_currency: str
) -> pd.DataFrame:
    for prod_id, curr in zip(product_ids, product_curr, strict=True):
        prices_df.loc[:, prod_id] = prices_df[prod_id].mul(fx_rates_df.loc[prices_df.index, f'{curr}/{base_currency}'])
    return prices_df


def _dividends_to_base_currency(
    dividends_df: pd.DataFrame,
    fx_rates_df: pd.DataFrame,
    base_currency: str,
    conversions: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Dividends in the base currency: at the rate of the conversions that took them (dividend_fx), at the market rate
    of their value date without one (or not converted yet).
    """
    market = _market_rates(dividends_df, fx_rates_df, base_currency)
    if conversions is not None and not conversions.empty:
        rates = realized_rates(dividends_df, conversions, market).to_numpy()
    else:
        rates = market
    dividends_df.loc[:, 'fx_rate'] = rates
    dividends_df.loc[:, 'amount_base_currency'] = dividends_df['change'].mul(dividends_df['fx_rate'])
    return dividends_df


def _costs_to_base_currency(
    costs_df: pd.DataFrame, index: pd.DatetimeIndex, fx_rates_df: pd.DataFrame, base_currency: str
) -> pd.DataFrame:
    """Account costs on the backtest days (the first day on or after their value date; those before the backtest on
    its first day) in the base currency, at the market rate of that day.
    """
    dates = pd.DatetimeIndex([reset_time(ts) for ts in costs_df['value_date']])
    positions = index.searchsorted(dates).clip(0, len(index) - 1)
    costs_df.loc[:, 'Date'] = index[positions]
    costs_df.loc[:, 'amount_base_currency'] = costs_df['change'].to_numpy() * _market_rates(
        costs_df, fx_rates_df, base_currency
    )
    return costs_df


def _market_rates(lines: pd.DataFrame, fx_rates_df: pd.DataFrame, base_currency: str) -> np.ndarray:
    """The market rate of each line (Date, currency) into the base currency on its date."""
    return np.array(
        [
            fx_rates_df.loc[date, f'{currency}/{base_currency}']
            for date, currency in zip(lines['Date'], lines['currency'], strict=True)
        ],
        dtype=float,
    )


def warn_unknown_movements(account: Account, movements_df: pd.DataFrame):
    """Log a warning for the statement lines with an amount that no pattern recognizes (e.g. a new kind of fee): the
    backtest leaves them out, so its cash would drift from Degiro's.
    """
    known = '|'.join(
        [
            DIVIDEND_PATTERN,
            FX_PATTERN,
            DEPOSIT_PATTERN,
            SPLIT_PATTERN,
            PRODUCT_CHANGE_PATTERN,
            ACCOUNT_COST_PATTERN,
            ELSEWHERE_PATTERN,
        ]
    )
    unknown = movements_df[
        ~movements_df['description'].str.contains(known, na=False) & movements_df['change'].fillna(0).ne(0)
    ]
    if unknown.empty:
        return
    totals = unknown.groupby(['description', 'currency'])['change'].sum()
    logger.warning(
        "%s: %d statement lines not recognized, left out of the backtest (its cash will differ from Degiro's): %s",
        account.name,
        len(unknown),
        '; '.join(f'{description} {currency} {amount:,.2f}' for (description, currency), amount in totals.items()),
    )


def warn_stale_prices(prices_df: pd.DataFrame, ts_end: pd.Timestamp, label: str):
    """Log a warning for each instrument without a price on the last day (the backtest repeats its last price)."""
    for instrument in prices_df.columns:
        if pd.notna(prices_df[instrument].get(ts_end)):
            continue
        # the prices may go on after the missing day (a later day already published)
        last = prices_df.loc[prices_df.index < ts_end, instrument].last_valid_index()
        logger.warning(
            '%s: no price of %s on %s (last before on %s): its last price is repeated',
            label,
            instrument,
            ts_end.date(),
            None if last is None else last.date(),
        )


def account_benchmark(account: Account) -> Benchmark:
    """Benchmark of an account: the saved one, or the default one of its currency (ValueError if there is none)."""
    benchmark = query_benchmark(account.name) or DEFAULT_BENCHMARKS.get(account.currency)
    if benchmark is None:
        raise ValueError(f'{account.name} has no benchmark')
    return benchmark


def backtest_portfolio_benchmark(account: Account, index: pd.DatetimeIndex) -> PortfolioBacktestData:
    """Backtest of the benchmark of an account over the given dates (saved)."""
    benchmark = account_benchmark(account)
    # one column per instrument, in the order of the weights
    prices_adj_df = get_benchmark_adj_prices(account, benchmark)
    warn_stale_prices(prices_adj_df, ts_end=index[-1], label=f'Benchmark of {account.name}')
    backtest_data_benchmark = backtest_portfolio(
        name=f'{account.name}_benchmark',
        prices_df=prices_adj_df.reindex(index=index).ffill(),
        target_exp=[c.weight for c in benchmark.components],
        curr_base=account.currency,
        freq_rebalancing=benchmark.rebalancing_freq,
    )
    save_backtest_data(hist_portfolio_data=backtest_data_benchmark)
    return backtest_data_benchmark


def refresh_benchmark(account: Account) -> PortfolioBacktestData:
    """Recompute and save the backtest of the benchmark of an account and the performance of the account against it,
    from the saved backtest of the account (after a change of the benchmark; no download from Degiro).
    """
    hist_portfolio_data = load_backtest_data(name=account.name)
    hist_benchmark_data = backtest_portfolio_benchmark(account=account, index=hist_portfolio_data.nav.index)
    compute_portfolio_performance(
        account=account, hist_portfolio_data=hist_portfolio_data, hist_benchmark_data=hist_benchmark_data
    )
    return hist_benchmark_data


def refresh_account(account: Account):
    """Fetch new data from Degiro, then recompute and save backtest and performance of portfolio and benchmark."""
    account = update_data(account=account)
    hist_portfolio_data = backtest_portfolio_account(account=account)
    hist_benchmark_data = backtest_portfolio_benchmark(account=account, index=hist_portfolio_data.nav.index)
    compute_portfolio_performance(
        account=account, hist_portfolio_data=hist_portfolio_data, hist_benchmark_data=hist_benchmark_data
    )
