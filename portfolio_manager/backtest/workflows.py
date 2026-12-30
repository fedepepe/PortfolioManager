"""Data update and backtests of the accounts and their benchmarks."""

import logging
import os
import time
from dataclasses import asdict

import pandas as pd

from portfolio_manager.analytics.performance import compute_portfolio_performance
from portfolio_manager.backtest.adjusted_prices import get_benchmark_adj_prices, yahoo_prices_ahead
from portfolio_manager.backtest.engine import backtest_portfolio
from portfolio_manager.backtest.portfolio import PortfolioBacktestData
from portfolio_manager.brokers.base import broker_adapter
from portfolio_manager.brokers.degiro.charts import recording_fx_pairs
from portfolio_manager.brokers.ledger import AccountLedger, CashKind, market_rates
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
from portfolio_manager.utils.progress import report_step

logger = logging.getLogger(__name__)

BACKTESTS = 'backtests'  # kind of derived result (folder of the Parquet tables)
# former name -> name of the tables of a backtest, for the backtests saved before the renaming (until saved again)
FORMER_TABLE_NAMES = {'account_costs': 'other_account_costs'}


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
    if fields is not None:
        fields = fields + [old for old, new in FORMER_TABLE_NAMES.items() if new in fields]
    return PortfolioBacktestData(
        name=name,
        freq=attributes.get('freq'),
        id_symbol_map=dict(id_symbol_map) if id_symbol_map is not None else None,
        **_with_current_names(load_tables(folder, names=fields)),
    )


def _with_current_names(tables: dict) -> dict:
    """The tables of a backtest under their current names (see FORMER_TABLE_NAMES)."""
    return {FORMER_TABLE_NAMES.get(name, name): table for name, table in tables.items()}


def backtest_saved_at(name: str) -> float | None:
    """Time the saved backtest was computed, None if there is none."""
    folder = derived_folder(BACKTESTS, name)
    if has_tables(folder):
        return load_attributes(folder)['saved_at']
    excel_file = os.path.join(DATA_DIR, f'{fu.to_file_name(name)}.xlsx')
    return os.path.getmtime(excel_file) if os.path.isfile(excel_file) else None


BACKTEST_SERIES_FIELDS = ['nav', 'cum_time_weighted_return', 'deposits', 'other_account_costs']


def load_backtest_data_excel(name: str, fields: list[str] | None = None) -> PortfolioBacktestData:
    """Backtest saved as an Excel file (before the Parquet tables)."""
    data_dict = _with_current_names(fu.load_df_dict_from_excel(file_name=name, folder_name=DATA_DIR))
    if fields is not None:
        data_dict = {k: v for k, v in data_dict.items() if k in fields}
    # series are saved as one-column sheets: restore them as series
    for field in BACKTEST_SERIES_FIELDS:
        if isinstance(data_dict.get(field), pd.DataFrame) and data_dict[field].shape[1] == 1:
            data_dict[field] = data_dict[field].iloc[:, 0]
    data_dict['name'] = name
    return PortfolioBacktestData(**data_dict)


def update_data(account: Account) -> Account:
    """Download the new records of an account from its broker; returns the account with its base currency."""
    return broker_adapter(account).update(account)


def backtest_portfolio_account(account: Account) -> PortfolioBacktestData:
    """Backtest of the account from its saved records (its broker's ledger), saved to its file."""
    report_step('Reading the stored records…')  # the ledger (bringing its Yahoo prices up to date is a step of its own)
    ledger = broker_adapter(account).ledger(account)
    report_step('Backtesting the portfolio…')
    backtest_data = backtest_ledger(account, ledger)
    save_backtest_data(hist_portfolio_data=backtest_data)
    return backtest_data


def backtest_ledger(account: Account, ledger: AccountLedger) -> PortfolioBacktestData:
    """Backtest of the ledger of an account, in its base currency: every day of the prices from two days before the
    first trade (without trades: from the first deposit), from no cash. Its first day holds the deposits before the
    first trade only (the NAV starts from them), the second one the other cash events before it (e.g. interest),
    counted in the cumulative PnL. Amounts without a base amount get it at the market rate of their day; amounts in a
    currency the account keeps no cash in are credited in the base currency, at their base amount (see brokers.ledger).
    """
    base = account.currency
    trades = ledger.trades.copy()
    product_ids = ledger.instruments.index.to_list()
    dividends = ledger.cash_of(CashKind.DIVIDEND)
    deposits = ledger.cash_of(CashKind.DEPOSIT)
    other_account_costs = ledger.cash_of(CashKind.OTHER_ACCOUNT_COST)
    interest = ledger.cash_of(CashKind.INTEREST)
    conversions = ledger.cash_of(CashKind.CONVERSION)

    if not trades.empty:
        first_trade = ledger.prices.index.searchsorted(trades['day'].iloc[0])
        ts_start = ledger.prices.index[max(first_trade - 2, 0)]
    elif not deposits.empty:  # no trade yet: from the first deposit
        first_deposit = reset_time(deposits['value_date'].min())
        ts_start = ledger.prices.index[min(ledger.prices.index.searchsorted(first_deposit), len(ledger.prices) - 1)]
    else:
        raise ValueError(f'{account.name}: no trade and no deposit yet, nothing to backtest')
    prices_df = ledger.prices.loc[ledger.prices.index >= ts_start, product_ids].ffill()
    fx_rates_df = ledger.fx_rates.loc[ledger.fx_rates.index >= ts_start, :].reindex(prices_df.index).ffill()
    # the backtest day of each cash event: its value date (deposits before the first trade: the first day); other
    # account costs, interest and conversions on the first day on or after it, from the second one
    dividends['day'] = [reset_time(ts) for ts in dividends['value_date']]
    first_trade_day = trades['day'].iloc[0] if not trades.empty else None
    deposits['day'] = [
        prices_df.index[0]
        if first_trade_day is not None and reset_time(ts) < first_trade_day
        else max(reset_time(ts), prices_df.index[0])
        for ts in deposits['value_date']
    ]
    for events in (other_account_costs, interest, conversions):
        events['day'] = first_day_on_or_after(events['value_date'], prices_df.index[1:])
    for events in (dividends, deposits):
        assert all(d in prices_df.index for d in events['day'])
    for events in (dividends, deposits, other_account_costs, interest, conversions):
        fill_amount_base(events, fx_rates_df, base)
    fill_amount_base(trades, fx_rates_df, base, columns=(('amount', 'amount_base'), ('fees', 'fees_base')))
    if ledger.cash_currencies is not None:
        for flows in (trades, dividends, deposits, other_account_costs, interest, conversions):
            credit_in_base_currency(flows, ledger.cash_currencies, base)

    product_curr = ledger.instruments['currency'].to_list()
    prices_df = _prices_to_base_currency(prices_df, product_ids, product_curr, fx_rates_df, base)
    return backtest_portfolio(
        account=account,
        prices_df=prices_df,
        trades_df=trades,
        curr_base=base,
        initial_cash_balance=0.0,
        dividends_df=dividends,
        fx_rates_df=fx_rates_df,
        deposits_df=deposits,
        other_account_costs_df=other_account_costs,
        interest_df=interest if not interest.empty else None,
        conversions_df=conversions if not conversions.empty else None,
        close_adj_df=ledger.adjusted_prices,
        id_symbol_map=dict(zip(product_ids, ledger.instruments['symbol'].to_list(), strict=True)),
    )


def first_day_on_or_after(dates: pd.Series, index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The first day of the index on or after each date (without time); dates before the index: its first day, after
    it: its last.
    """
    days = pd.DatetimeIndex([reset_time(ts) for ts in dates])
    return index[index.searchsorted(days).clip(0, len(index) - 1)]


def fill_amount_base(
    flows: pd.DataFrame, fx_rates: pd.DataFrame, base: str, columns: tuple = (('amount', 'amount_base'),)
):
    """The cash flows (day, currency and each pair of columns: amount, base amount) without a base amount get it at
    the market rate of their day (in place).
    """
    for amount_column, base_column in columns:
        missing = flows[base_column].isna().to_numpy()
        if missing.any():
            lines = flows.loc[missing, :]
            rates = market_rates(lines['day'], lines['currency'], fx_rates, base)
            flows.loc[missing, base_column] = lines[amount_column].to_numpy() * rates


def credit_in_base_currency(flows: pd.DataFrame, cash_currencies: list[str], base: str):
    """The cash flows in a currency the account keeps no cash in become flows of the base currency, of their base
    amounts (in place).
    """
    other = ~flows['currency'].isin([*cash_currencies, base])
    if not other.any():
        return
    for amount_column, base_column in (('amount', 'amount_base'), ('fees', 'fees_base')):
        if amount_column in flows:
            flows.loc[other, amount_column] = flows.loc[other, base_column]
    flows.loc[other, 'currency'] = base


def _prices_to_base_currency(
    prices_df: pd.DataFrame, product_ids: list, product_curr: list, fx_rates_df: pd.DataFrame, base_currency: str
) -> pd.DataFrame:
    for prod_id, curr in zip(product_ids, product_curr, strict=True):
        prices_df.loc[:, prod_id] = prices_df[prod_id].mul(fx_rates_df.loc[prices_df.index, f'{curr}/{base_currency}'])
    return prices_df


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
    report_step('Updating the benchmark prices…')
    prices_adj_df = get_benchmark_adj_prices(account, benchmark)
    warn_stale_prices(prices_adj_df, ts_end=index[-1], label=f'Benchmark of {account.name}')
    report_step('Backtesting the benchmark…')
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
    from the saved backtest of the account (after a change of the benchmark; no download from the broker).
    """
    hist_portfolio_data = load_backtest_data(name=account.name)
    hist_benchmark_data = backtest_portfolio_benchmark(account=account, index=hist_portfolio_data.nav.index)
    compute_portfolio_performance(
        account=account, hist_portfolio_data=hist_portfolio_data, hist_benchmark_data=hist_benchmark_data
    )
    return hist_benchmark_data


def refresh_account(account: Account):
    """Fetch new data from the broker, then recompute and save backtest and performance of portfolio and benchmark.
    The stored Yahoo prices are brought up to date meanwhile (see yahoo_prices_ahead); the currency pairs the update
    reads are recorded, for the next one to download only those (see recording_fx_pairs).
    """
    with yahoo_prices_ahead(account, _benchmark_tickers(account)), recording_fx_pairs(account):
        account = update_data(account=account)
        hist_portfolio_data = backtest_portfolio_account(account=account)
        hist_benchmark_data = backtest_portfolio_benchmark(account=account, index=hist_portfolio_data.nav.index)
    compute_portfolio_performance(
        account=account, hist_portfolio_data=hist_portfolio_data, hist_benchmark_data=hist_benchmark_data
    )


def _benchmark_tickers(account: Account) -> list[str]:
    # the stored listings of the benchmark of an account (none without a benchmark, e.g. before its first update)
    try:
        return [c.ticker for c in account_benchmark(account).components if c.ticker is not None]
    except ValueError:
        return []
