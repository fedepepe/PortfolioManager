import numpy as np
import pandas as pd
import pytest

from portfolio_manager.backtest.engine import align_df_to_index, backtest_portfolio


def test_align_df_to_index_moves_dates_to_last_available_date():
    index = pd.DatetimeIndex(['2021-01-28', '2021-01-29', '2021-02-01', '2021-02-26'])
    df = pd.DataFrame({'w': [1.0, 2.0, 3.0]}, index=pd.DatetimeIndex(['2021-01-01', '2021-01-31', '2021-02-28']))
    aligned = align_df_to_index(df, index)
    # 2021-01-01 is before the index (dropped); month-ends on weekends move to the previous trading day
    assert aligned.index.tolist() == [pd.Timestamp('2021-01-29'), pd.Timestamp('2021-02-26')]
    assert aligned['w'].tolist() == [2.0, 3.0]


def test_constant_prices_keep_nav_less_costs(prices):
    flat = pd.DataFrame(100.0, index=prices.index[:60], columns=['A', 'B'])
    data = backtest_portfolio(name='flat', prices_df=flat, target_exp=[0.5, 0.5], freq_rebalancing='M')
    # bought once (10 bp on 99.9% of 1e6), never traded again because nothing moves
    assert data.transaction_value.abs().sum(axis=1).gt(0).sum() == 1
    assert data.nav.iloc[-1] == pytest.approx(1e6 - 1e-3 * 0.999 * 1e6, rel=1e-6)
    assert (data.effective_weights['Cash'] >= 0).all()


def test_target_weights_follow_monthly_rebalancing(prices):
    weights = pd.DataFrame(0.25, index=prices.resample('M').last().index, columns=prices.columns)
    data = backtest_portfolio(name='equal', prices_df=prices, target_exp=weights)
    trade_days = data.transaction_value.index[data.transaction_value.abs().sum(axis=1) > 0]
    # trades only on rebalancing dates (last trading day of a month)
    assert trade_days.isin(prices.index.to_series().resample('M').last()).all()
    held = data.effective_weights.drop(columns='Cash').loc[trade_days]
    assert (held.sub(0.25).abs() <= 0.0101).all().all()
    assert (data.effective_weights['Cash'] >= 0).all()
    assert data.cum_time_weighted_return.iloc[0] == pytest.approx(0.0)


def test_simulated_fees_are_paid_in_the_instruments_pnl(prices):
    # fees are negative cash flows, as in the account backtest: the instruments' PnLs add up to the NAV's change
    weights = pd.DataFrame(0.25, index=prices.resample('M').last().index, columns=prices.columns)
    data = backtest_portfolio(name='equal', prices_df=prices, target_exp=weights, freq_rebalancing='M')
    rebalancing_fees = data.transaction_costs.iloc[1:]
    assert (data.transaction_costs <= 0).all().all() and rebalancing_fees.sum().sum() < 0
    total_pnl = data.cum_pnl.sum(axis=1, min_count=1).fillna(0.0)
    np.testing.assert_allclose(data.nav, data.nav.iloc[0] + total_pnl, rtol=1e-12)


def test_nan_target_weights_keep_units_in_minimal_rebalance(prices):
    # NaN targets are never "beyond tolerance", so a minimal rebalance keeps the units held
    idx = prices.resample('M').last().index[:3]
    weights = pd.DataFrame(0.24, index=idx, columns=prices.columns)
    weights.iloc[2] = np.nan
    data = backtest_portfolio(name='nan', prices_df=prices.loc[: idx[2] + pd.Timedelta(days=5)], target_exp=weights)
    units = data.units.drop(columns='Cash')
    assert (units.iloc[-1] > 0).all()
    assert units.iloc[-1].equals(units.loc[: idx[1]].iloc[-1])


def test_an_instrument_without_prices_yet_leaves_the_others_traded(prices_late_asset):
    # A3 has no price before July 2021: the others are bought from the first day, the cash and NAV stay numbers
    data = backtest_portfolio(name='late', prices_df=prices_late_asset, target_exp=[0.25] * 4, freq_rebalancing='M')
    first_day = data.units.iloc[0]
    assert (first_day.drop(['A3', 'Cash']) > 0).all() and first_day['A3'] == 0
    assert data.nav.notna().all() and data.units['Cash'].notna().all()
    assert data.units['A3'].iloc[-1] > 0  # bought once it trades


def test_target_weights_apply_to_their_instruments_in_any_column_order(prices):
    weights = pd.DataFrame([[0.4, 0.3, 0.2, 0.1]], index=prices.index[:1], columns=prices.columns)
    in_order = backtest_portfolio(name='a', prices_df=prices.iloc[:5], target_exp=weights)
    reversed_columns = backtest_portfolio(
        name='b', prices_df=prices.iloc[:5], target_exp=weights[weights.columns[::-1]]
    )
    pd.testing.assert_frame_equal(in_order.units, reversed_columns.units)
    held = in_order.effective_weights.iloc[0].drop('Cash')
    assert held.sort_values().index.to_list() == list(prices.columns[::-1])  # the largest weight to the first


def test_account_replays_trades_dividends_and_deposits(prices):
    from portfolio_manager.config.accounts import Account, Brokers

    prices = prices.iloc[:30, :2]
    days = prices.index
    trades = pd.DataFrame(
        {
            'day': [days[2]],
            'instrument': ['A0'],
            'units': [10.0],
            'currency': 'EUR',
            'amount': [-1000.0],
            'fees': [-2.0],
            'amount_base': [-1000.0],
            'fees_base': [-2.0],
        }
    )
    dividends = pd.DataFrame(
        {'day': [days[10]], 'instrument': ['A0'], 'currency': 'EUR', 'amount': [5.0], 'amount_base': [5.0]}
    )
    deposits = pd.DataFrame(
        {'day': [days[0], days[20]], 'currency': 'EUR', 'amount': [2000.0, 500.0], 'amount_base': [2000.0, 500.0]}
    )
    data = backtest_portfolio(
        prices_df=prices,
        account=Account('Portfolio EUR', Brokers.DEGIRO, 'config_2.json', 'EUR'),
        trades_df=trades,
        initial_cash_balance=0.0,
        dividends_df=dividends,
        deposits_df=deposits,
    )
    assert data.units['A0'].iloc[-1] == 10
    assert data.units['Cash'].iloc[-1] == pytest.approx(2000.0 - 1000.0 - 2.0 + 5.0 + 500.0)
    assert data.dividends['A0'].sum() == 5.0
    assert data.deposits.sum() == 2500.0
    # the cumulative time-weighted return ignores deposits: the 500 deposit is not counted as a return
    growth = data.cum_time_weighted_return.add(1.0)
    assert growth.iloc[20] == pytest.approx(growth.iloc[19] * (data.nav.iloc[20] - 500.0) / data.nav.iloc[19])


def test_the_cash_events_are_grouped_by_day_in_their_order():
    from portfolio_manager.backtest.engine import _by_day

    days = pd.to_datetime(['2026-12-28', '2026-12-29', '2026-12-28'])
    events = pd.DataFrame({'day': days, 'currency': ['CHF', 'USD', 'EUR'], 'amount': [1.0, 2.0, 3.0]})
    grouped = _by_day(events)
    assert list(grouped) == [pd.Timestamp('2026-12-28'), pd.Timestamp('2026-12-29')]
    assert grouped[pd.Timestamp('2026-12-28')]['currency'].tolist() == ['CHF', 'EUR']  # the order of the day kept
    assert _by_day(None) == {} and _by_day(events.iloc[:0]) == {}
