"""Day-by-day backtest of a portfolio."""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from portfolio_manager.analytics.metrics import cum_time_weighted_return
from portfolio_manager.backtest.account_portfolio import AccountPortfolio
from portfolio_manager.backtest.portfolio import Currencies, Portfolio, PortfolioBacktestData, PortfolioGeneric
from portfolio_manager.config.accounts import Account

logger = logging.getLogger(__name__)

# column of the cumulative PnL: the costs of the account other than the trades' (in the instruments' PnLs): fees of
# no instrument, costs of the conversions
OTHER_ACCOUNT_COSTS = 'Other account costs'
# column of the cumulative PnL of an account: the result of its cash, interest and the rate moves on the foreign cash
CASH_RESULT = 'Cash result'


def align_to_index(dates: pd.DatetimeIndex, index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Map each date to the last date in index on or before it (NaT if none)."""
    pos = index.searchsorted(dates, side='right') - 1
    return pd.DatetimeIndex([index[p] if p >= 0 else pd.NaT for p in pos])


def align_df_to_index(df: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Move the dates of df to the price index (last date on or before); keep the last per date."""
    df = df.copy()
    df.index = align_to_index(pd.DatetimeIndex(df.index), index)
    df = df[df.index.notna()]
    return df[~df.index.duplicated(keep='last')]


@dataclass
class _DailyRecords:
    """Values recorded for each day of the backtest (rows) and instrument (columns)."""

    units: np.ndarray
    effective_weights: np.ndarray
    txn_values: np.ndarray
    txn_costs: np.ndarray
    dividends: np.ndarray
    nav: np.ndarray
    cash_balance: np.ndarray
    deposits: np.ndarray
    other_account_costs: np.ndarray
    cash_result: np.ndarray
    dividend_fx: np.ndarray  # currency effects on the cash of each instrument's dividends
    cash_balances: list  # balance of each currency (dict) per day, with foreign cash

    @classmethod
    def empty(cls, prices_df: pd.DataFrame) -> '_DailyRecords':
        n_days = len(prices_df)
        return cls(
            units=np.zeros_like(prices_df),
            effective_weights=np.zeros_like(prices_df),
            txn_values=np.zeros_like(prices_df),
            txn_costs=np.zeros_like(prices_df),
            dividends=np.zeros_like(prices_df),
            nav=np.zeros(n_days),
            cash_balance=np.zeros(n_days),
            deposits=np.zeros(n_days),
            other_account_costs=np.zeros(n_days),
            cash_result=np.zeros(n_days),
            dividend_fx=np.zeros_like(prices_df),
            cash_balances=[],
        )


def backtest_portfolio(
    prices_df: pd.DataFrame,
    name: str | None = None,
    account: Account | None = None,
    target_exp: pd.DataFrame | list | None = None,
    target_units: pd.DataFrame | None = None,
    trades_df: pd.DataFrame | None = None,
    curr_base: Currencies = Currencies.USD,
    initial_cash_balance: float = 1e6,
    dividends_df: pd.DataFrame | None = None,
    fx_rates_df: pd.DataFrame | None = None,
    deposits_df: pd.DataFrame | None = None,
    other_account_costs_df: pd.DataFrame | None = None,
    interest_df: pd.DataFrame | None = None,
    conversions_df: pd.DataFrame | None = None,
    close_adj_df: pd.DataFrame | None = None,
    freq_rebalancing: str | None = None,
    id_symbol_map: dict | None = None,
    txn_costs_prop_bp: float = 10,
    txn_costs_fixed: float = 0.0,
    txn_costs_max: float | None = None,
) -> PortfolioBacktestData:
    """Daily simulation of a portfolio driven by one of (in order of precedence): target weights (a frame by date, or
    fixed weights rebalanced every freq_rebalancing), target units by date, or the trades of an account (ledger trades,
    see brokers.ledger). The cash also receives the dividends (dividends_df: day, instrument, currency, amount,
    amount_base), the deposits and withdrawals (deposits_df: day, currency, amount, amount_base; left out of the
    performance), the other account costs (other_account_costs_df: same columns; fees not of an instrument; part of
    the performance, in the cumulative PnL as their own column), the interest on the cash (interest_df: same columns;
    part of the performance, in the cash result) and the legs of the currency conversions (conversions_df: same
    columns, by booking time: the legs of a conversion share it; amount_base: the market value of each leg, the sum of
    the legs the cost of the conversion, an other account cost). An account keeps its cash in each currency of these
    flows (initial_cash_balance: in the base currency), valued at the rates of fx_rates_df. Its cash result, a column
    of the cumulative PnL: the interest and the currency result (see AccountPortfolio). Simulated portfolios keep the
    base currency only, and pay transaction costs on their trades: txn_costs_prop_bp basis points of the value of
    each, plus txn_costs_fixed (base currency) for each instrument traded, at most txn_costs_max for each (None: no
    cap).

    The yields of each instrument and year are on the average cost of its units held: the dividends (yield_dividends)
    and the whole PnL (yield_total), both with the currency effects on the cash of the instrument's dividends.
    """
    if name is None and account is None:
        raise AttributeError
    if account is not None:
        name, curr_base = account.name, account.currency

    tickers = prices_df.columns.to_list()
    # align target dates to the price index (e.g. month-ends falling on weekends or holidays), and target weights to
    # its columns: the days are computed on NumPy rows, in the order of the columns
    if isinstance(target_exp, pd.DataFrame):
        target_exp = align_df_to_index(target_exp, prices_df.index).reindex(columns=tickers)
    if target_units is not None:
        target_units = align_df_to_index(target_units, prices_df.index)

    flows = [
        f
        for f in (trades_df, dividends_df, deposits_df, other_account_costs_df, interest_df, conversions_df)
        if f is not None
    ]
    foreign = _foreign_currencies(flows, curr_base) if account is not None else []
    portfolio = _build_portfolio(
        prices_df, account, curr_base, initial_cash_balance, foreign, txn_costs_prop_bp, txn_costs_fixed, txn_costs_max
    )
    rebalancing_dates = _rebalancing_dates(prices_df.index, freq_rebalancing)
    trade_dates = set(trades_df['day']) if trades_df is not None else set()
    records = _DailyRecords.empty(prices_df)
    # the cash events of each day, grouped once (a day without events looks up nothing)
    dividends_by_day, deposits_by_day, other_account_costs_by_day, interest_by_day, conversions_by_day = (
        _by_day(events) for events in (dividends_df, deposits_df, other_account_costs_df, interest_df, conversions_df)
    )
    prices = prices_df.to_numpy(dtype=float)  # a row a day: much faster to compute on than a Series

    for t, date in enumerate(prices_df.index):
        current_prices = prices[t]
        if foreign:
            portfolio.start_day({c: fx_rates_df.at[date, f'{c}/{curr_base}'] for c in foreign})
        rebalanced = _rebalance(
            portfolio,
            date,
            current_prices,
            target_exp,
            target_units,
            trades_df,
            trade_dates,
            is_first_day=t == 0,
            rebalancing_dates=rebalancing_dates,
        )
        if rebalanced:
            records.txn_values[t, :] = portfolio.txn_values
            records.txn_costs[t, :] = portfolio.txn_costs
        if date in dividends_by_day:
            records.dividends[t, :] += _add_dividends(portfolio, dividends_by_day[date], tickers)
        if date in deposits_by_day:
            records.deposits[t] = _book_cash(portfolio, deposits_by_day[date])
        if date in other_account_costs_by_day:
            records.other_account_costs[t] = _book_cash(portfolio, other_account_costs_by_day[date])
        if date in interest_by_day:
            records.cash_result[t] = _book_cash(portfolio, interest_by_day[date])
        if date in conversions_by_day:
            records.other_account_costs[t] += _book_conversions(portfolio, conversions_by_day[date])
        if foreign:
            records.cash_result[t] += portfolio.currency_result
            records.dividend_fx[t, :] = portfolio.dividend_fx
            records.cash_balances.append(portfolio.cash_balances())
        records.units[t, :] = portfolio.current_units
        records.cash_balance[t] = portfolio.get_current_cash_balance()
        records.effective_weights[t, :] = portfolio.get_effective_weights(current_prices=current_prices)
        records.nav[t] = portfolio.get_nav(current_prices=current_prices)

    return _to_backtest_data(
        name,
        prices_df,
        records,
        fx_rates_df,
        close_adj_df,
        id_symbol_map,
        has_other_account_costs=other_account_costs_df is not None or conversions_df is not None,
        has_foreign_cash=bool(foreign),
        has_cash_result=bool(foreign) or interest_df is not None,
    )


def _foreign_currencies(flows: list[pd.DataFrame], base: str) -> list[str]:
    """The currencies other than the base of the cash flows."""
    currencies = set()
    for flow in flows:
        currencies |= set(flow['currency'])
    return sorted(currencies - {base})


def _build_portfolio(
    prices_df: pd.DataFrame,
    account: Account | None,
    curr_base: Currencies,
    initial_cash_balance: float,
    foreign_currencies: list[str],
    txn_costs_prop_bp: float = 10,
    txn_costs_fixed: float = 0.0,
    txn_costs_max: float | None = None,
) -> PortfolioGeneric:
    """An account replays its trades; otherwise a simulated portfolio rebalanced to targets."""
    tickers = prices_df.columns.to_list()
    if account is not None:
        return AccountPortfolio(
            tickers=tickers,
            base_currency=account.currency,
            initial_cash_balance=initial_cash_balance,
            foreign_currencies=foreign_currencies,
        )
    return Portfolio(
        tickers=tickers,
        base_currency=curr_base,
        initial_cash_balance=initial_cash_balance,
        txn_costs_prop_bp=txn_costs_prop_bp,
        txn_costs_fixed=txn_costs_fixed,
        txn_costs_max=txn_costs_max,
        max_target_dev=0.01,
        min_cash_amount=0.0,
        min_cash_ratio=0.001,  # 0.1% of the NAV kept in cash to pay the transaction costs
    )


def _rebalancing_dates(index: pd.DatetimeIndex, freq_rebalancing: str | None) -> pd.DatetimeIndex:
    """Every day, or the last available trading date of each period."""
    if freq_rebalancing is None:
        return index
    return pd.DatetimeIndex(index.to_series().resample(freq_rebalancing).last().dropna())


def _rebalance(
    portfolio: PortfolioGeneric,
    date: pd.Timestamp,
    current_prices: np.ndarray,
    target_exp: pd.DataFrame | list | None,
    target_units: pd.DataFrame | None,
    trades_df: pd.DataFrame | None,
    trade_dates: set,
    is_first_day: bool,
    rebalancing_dates: pd.DatetimeIndex,
) -> bool:
    """Rebalances the portfolio if the date calls for it; returns whether it did."""
    if target_exp is not None:
        if isinstance(target_exp, pd.DataFrame):
            if date not in target_exp.index:
                return False
            portfolio.rebalance(target_exp=target_exp.loc[date, :].to_numpy(dtype=float), current_prices=current_prices)
        elif isinstance(target_exp, list):
            if not (is_first_day or date in rebalancing_dates):
                return False
            portfolio.rebalance(target_exp=np.array(target_exp), current_prices=current_prices)
        else:
            return False
    elif target_units is not None:
        if date not in target_units.index:
            return False
        portfolio.rebalance(units=target_units.loc[date, :], current_prices=current_prices)
    elif trades_df is not None:
        if date not in trade_dates:
            return False
        portfolio.rebalance(trades=trades_df.loc[trades_df['day'] == date])
    else:
        return False
    return True


def _by_day(events: pd.DataFrame | None) -> dict[pd.Timestamp, pd.DataFrame]:
    """The events of each day (their day column), in their order; none without events."""
    if events is None or events.empty:
        return {}
    return {pd.Timestamp(day): day_events for day, day_events in events.groupby('day', sort=False)}


def _add_dividends(portfolio: PortfolioGeneric, div_day: pd.DataFrame, tickers: list) -> np.ndarray:
    """Credits the dividends paid on a day (its dividends); returns them by instrument."""
    dividends = np.zeros(len(tickers))
    for instrument, currency, amount, amount_base in zip(
        *(div_day[c] for c in ['instrument', 'currency', 'amount', 'amount_base']), strict=True
    ):
        portfolio.book(currency, amount, amount_base, instrument=instrument)
        dividends[tickers.index(instrument)] += amount_base
    return dividends


def _book_cash(portfolio: PortfolioGeneric, day: pd.DataFrame) -> float:
    """Adds the cash flows of a day (currency, amount, amount_base; negative: out of the account) to the cash of their
    currency; returns the total of their base amounts (counted in the results: deposits, other account costs,
    interest).
    """
    for currency in day['currency'].unique():
        in_currency = day.loc[day['currency'] == currency, :]
        amount = in_currency['amount'].sum()
        if amount:
            portfolio.book(currency, amount, in_currency['amount_base'].sum())
    return float(day['amount_base'].sum())


def _book_conversions(portfolio: AccountPortfolio, day: pd.DataFrame) -> float:
    """Books the legs of the currency conversions of a day (by booking time, shared by the legs of a conversion);
    returns their costs (the sum of the legs' base amounts). The cost of a conversion selling the cash of dividends is
    a currency effect on them, in proportion.
    """
    for _, legs in day.groupby(level=0, sort=False):
        spent, sold = np.zeros(len(portfolio.tickers)), 0.0
        for currency, amount, amount_base in zip(legs['currency'], legs['amount'], legs['amount_base'], strict=True):
            if amount:
                spent += portfolio.book(currency, amount, amount_base)
                if currency != portfolio.currency_base and amount < 0:
                    sold -= amount
        if sold:
            portfolio.dividend_fx += legs['amount_base'].sum() * spent / sold
    return float(day['amount_base'].sum())


def _cost_basis(units: pd.DataFrame, flows: pd.DataFrame) -> pd.DataFrame:
    """Average cost of the units of each instrument held at the end of each day: a purchase adds its cost (flows:
    negative, with its fees), a sale takes away the cost of the units sold (in proportion); none when none held.
    """
    held, paid = units.to_numpy(), -flows.to_numpy()
    basis = np.zeros_like(held)
    cost, before = np.zeros(held.shape[1]), np.zeros(held.shape[1])
    for t in range(len(held)):
        change = held[t] - before
        cost = np.where(change > 1e-9, cost + paid[t], cost)
        kept = np.divide(held[t], before, out=np.zeros_like(cost), where=before > 1e-9)
        cost = np.where(change < -1e-9, cost * kept, cost)
        cost = np.where(held[t] > 1e-9, cost, 0.0)
        basis[t], before = cost, held[t]
    return pd.DataFrame(basis, index=units.index, columns=units.columns)


def _to_backtest_data(
    name: str,
    prices_df: pd.DataFrame,
    records: _DailyRecords,
    fx_rates_df: pd.DataFrame | None,
    close_adj_df: pd.DataFrame | None,
    id_symbol_map: dict | None,
    has_other_account_costs: bool = False,
    has_foreign_cash: bool = False,
    has_cash_result: bool = False,
) -> PortfolioBacktestData:
    index, columns = prices_df.index, prices_df.columns

    def daily_frame(values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(values, columns=columns, index=index)

    units = daily_frame(records.units)
    effective_weights = daily_frame(records.effective_weights)
    effective_weights['Cash'] = records.cash_balance / records.nav
    nav = pd.Series(records.nav, name='NAV', index=index)
    txn_values = daily_frame(records.txn_values)
    txn_costs = daily_frame(records.txn_costs)
    dividends = daily_frame(records.dividends)
    deposits = pd.Series(records.deposits, name='Deposits', index=index)

    daily_pnl = prices_df.mul(units).diff().add(dividends).add(txn_values).add(txn_costs)
    cum_pnl = daily_pnl.cumsum()
    # the yields of each year, on the average cost of the units held (the day before; none: not held); the dividends
    # and the PnLs with the currency effects on the dividends' cash
    dividend_fx = daily_frame(records.dividend_fx) if has_foreign_cash else None
    if dividend_fx is not None:
        dividends_net, daily_pnl = dividends + dividend_fx, daily_pnl + dividend_fx
    else:
        dividends_net = dividends
    basis = _cost_basis(units, txn_values + txn_costs)
    basis_held = basis.shift(1).where(lambda b: b > 0)
    # a dividend on the day of the first purchase: on its cost; after the sale of all the units: on their last cost
    basis_dividends = basis_held.fillna(basis.where(basis > 0)).ffill()
    yield_dividends = dividends_net.div(basis_dividends).resample('Y').sum()
    yield_total = daily_pnl.resample('Y').sum().div(basis_held.resample('Y').mean())
    yield_total.loc['Total', :] = yield_total.sum()
    other_account_costs = (
        pd.Series(records.other_account_costs, name=OTHER_ACCOUNT_COSTS, index=index)
        if has_other_account_costs
        else None
    )
    # the instruments' PnLs, the other account costs, the cash result and the deposits add up to the change of the NAV
    # from the first day: like the instruments' PnLs, the other columns leave out the first day, in its NAV already
    # (e.g. costs from before the backtest, booked on its first day)
    if other_account_costs is not None:
        cum_pnl[OTHER_ACCOUNT_COSTS] = _cumulative_from_second_day(other_account_costs)
    if has_cash_result:
        cum_pnl[CASH_RESULT] = _cumulative_from_second_day(pd.Series(records.cash_result, index=index))
    cash_balances = pd.DataFrame(records.cash_balances, index=index) if has_foreign_cash else None
    # the return without the effect of deposits and withdrawals
    cum_twr = cum_time_weighted_return(nav, deposits)
    units['Cash'] = records.cash_balance

    return PortfolioBacktestData(
        name=name,
        nav=nav,
        cum_pnl=cum_pnl,
        yield_dividends=yield_dividends,
        yield_total=yield_total,
        units=units,
        target_weights=None,
        effective_weights=effective_weights,
        transaction_value=txn_values,
        transaction_costs=txn_costs,
        prices=prices_df,
        dividends=dividends.resample('M').sum(),
        fx_rates=fx_rates_df,
        deposits=deposits,
        other_account_costs=other_account_costs,
        cash_balances=cash_balances,
        dividend_currency_effects=dividend_fx.resample('M').sum() if dividend_fx is not None else None,
        cum_time_weighted_return=cum_twr,
        close_adj=_complete_adjusted_prices(name, prices_df, close_adj_df),
        id_symbol_map=id_symbol_map,
    )


def _cumulative_from_second_day(daily: pd.Series) -> pd.Series:
    """Cumulative sum of daily amounts from the second day (the first day: missing, as in the instruments' PnLs)."""
    daily = daily.copy()
    daily.iloc[0] = np.nan
    return daily.cumsum()


def _complete_adjusted_prices(name: str, prices_df: pd.DataFrame, close_adj_df: pd.DataFrame | None):
    """Adjusted prices over the backtest period; instruments without them use the backtest prices."""
    if close_adj_df is None:
        return None
    close_adj_df = close_adj_df.reindex(index=prices_df.index).ffill()
    missing_tickers = [t for t in prices_df if t not in close_adj_df]
    if missing_tickers and len(missing_tickers) == prices_df.shape[1]:
        logger.warning(
            '%s: no adjusted prices match the instruments of the portfolio, using unadjusted prices for all', name
        )
    close_adj_df[missing_tickers] = prices_df[missing_tickers]
    return close_adj_df[prices_df.columns]
