from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from portfolio_manager.backtest.engine import OTHER_ACCOUNT_COSTS
from portfolio_manager.backtest.workflows import backtest_ledger
from portfolio_manager.brokers.base import broker_adapter
from portfolio_manager.brokers.degiro.adapter import DegiroAdapter
from portfolio_manager.brokers.ledger import CASH_COLUMNS, AccountLedger, CashKind
from portfolio_manager.config.accounts import Account, Brokers

ACCOUNT = Account('Portfolio CHF', Brokers.DEGIRO, 'config.json', 'CHF')
DAYS = pd.bdate_range('2024-01-01', periods=10)


def cash_event(booked, kind, value_date, currency, amount, instrument=np.nan, amount_base=np.nan) -> dict:
    return {
        'booked': pd.Timestamp(booked),
        'kind': kind,
        'value_date': pd.Timestamp(value_date),
        'instrument': instrument,
        'currency': currency,
        'amount': amount,
        'amount_base': amount_base,
    }


def ledger(cash_currencies: list[str] | None = ('CHF',)) -> AccountLedger:
    # a CHF account: a CHF stock (100) and a USD stock (50, at 0.90 CHF), bought on the third day; by default its cash
    # in CHF only (foreign amounts credited in CHF, as at Degiro)
    trades = pd.DataFrame(
        {
            'day': [DAYS[2], DAYS[2]],
            'instrument': [1, 2],
            'units': [10.0, 4.0],
            'currency': 'CHF',
            'amount': [-1000.0, -180.0],
            'fees': [-1.0, -1.0],
            'amount_base': [-1000.0, -180.0],
            'fees_base': [-1.0, -1.0],
        },
        index=[DAYS[2] + pd.Timedelta(hours=10)] * 2,
    )
    cash = pd.DataFrame(
        [
            cash_event('2024-01-01 09:00', CashKind.DEPOSIT, '2024-01-01', 'CHF', 5000.0),  # before the first trade
            cash_event('2024-01-08 09:00', CashKind.DEPOSIT, '2024-01-08', 'CHF', 1000.0),
            cash_event('2024-01-09 05:00', CashKind.DIVIDEND, '2024-01-08', 'USD', 10.0, instrument=2),  # no rate
            cash_event('2024-01-10 05:00', CashKind.DIVIDEND, '2024-01-09', 'USD', 10.0, 2, amount_base=8.5),
            cash_event(
                '2024-01-02 05:00', CashKind.OTHER_ACCOUNT_COST, '2023-12-29', 'USD', -1.0
            ),  # before the backtest
        ]
    ).set_index('booked')[CASH_COLUMNS]
    return AccountLedger(
        trades=trades,
        cash=cash,
        instruments=pd.DataFrame({'symbol': ['CH1', 'US2'], 'currency': ['CHF', 'USD']}, index=[1, 2]),
        prices=pd.DataFrame({1: 100.0, 2: 50.0}, index=DAYS),
        fx_rates=pd.DataFrame({'USD/CHF': 0.90, 'CHF/CHF': 1.0}, index=DAYS),
        cash_currencies=None if cash_currencies is None else list(cash_currencies),
    )


def test_backtest_of_a_ledger():
    data = backtest_ledger(ACCOUNT, ledger())
    assert data.nav.index[0] == DAYS[0]  # from two days before the first trade
    assert data.units[1].iloc[-1] == 10.0 and data.units[2].iloc[-1] == 4.0
    assert data.prices[2].iloc[-1] == pytest.approx(45.0)  # in the base currency
    # a dividend without an amount in the base currency at the market rate, one with it at its own
    assert data.dividends[2].sum() == pytest.approx(9.0 + 8.5)
    # the cost before the backtest on its second day: the first one holds the deposit before the first trade only, the
    # NAV starts from it
    assert data.other_account_costs.sum() == pytest.approx(-0.90)
    assert data.other_account_costs.loc[DAYS[1]] == pytest.approx(-0.90)
    assert data.nav.iloc[0] == 5000.0
    assert data.deposits.loc[DAYS[0]] == 5000.0 and data.deposits.loc[DAYS[5]] == 1000.0
    assert data.deposits.sum() == 6000.0
    cash = 5000.0 - 1000.0 - 180.0 - 2.0 + 1000.0 + 9.0 + 8.5 - 0.90
    assert data.units['Cash'].iloc[-1] == pytest.approx(cash)
    assert data.nav.iloc[-1] == pytest.approx(cash + 10 * 100.0 + 4 * 45.0)
    # the cost is in the cumulative PnL: the PnLs and the deposits add up to the change of the NAV from the first day
    assert data.cum_pnl[OTHER_ACCOUNT_COSTS].iloc[-1] == pytest.approx(-0.90)
    total = data.cum_pnl.iloc[-1].sum() + data.deposits.iloc[1:].sum()
    assert data.nav.iloc[-1] - data.nav.iloc[0] == pytest.approx(total)
    assert data.id_symbol_map == {1: 'CH1', 2: 'US2'}


def test_cash_events_of_a_kind():
    deposits = ledger().cash_of(CashKind.DEPOSIT)
    assert deposits['amount'].tolist() == [5000.0, 1000.0]


def test_adapter_of_each_broker():
    assert isinstance(broker_adapter(ACCOUNT), DegiroAdapter)
    other = Account('Other', SimpleNamespace(value='Other broker'), 'other.json', 'CHF')
    with pytest.raises(NotImplementedError, match='Other broker'):
        broker_adapter(other)


def test_interest_in_the_cash_result():
    # interest on the cash: in the cash result (with the rate moves on the foreign cash), not in the other account costs
    base = ledger()
    interest = pd.DataFrame(
        [
            cash_event('2024-01-09 01:00', CashKind.INTEREST, '2024-01-08', 'CHF', -0.50),
            cash_event('2024-01-10 01:00', CashKind.INTEREST, '2024-01-09', 'USD', 1.00),  # credited in CHF (0.90)
        ]
    ).set_index('booked')[CASH_COLUMNS]
    base.cash = pd.concat([base.cash, interest])
    without = backtest_ledger(ACCOUNT, ledger())
    data = backtest_ledger(ACCOUNT, base)
    assert data.cum_pnl['Cash result'].iloc[-1] == pytest.approx(-0.50 + 0.90)
    assert data.other_account_costs.equals(without.other_account_costs)
    assert data.nav.iloc[-1] == pytest.approx(without.nav.iloc[-1] - 0.50 + 0.90)
    total = data.cum_pnl.iloc[-1].sum() + data.deposits.iloc[1:].sum()
    assert data.nav.iloc[-1] - data.nav.iloc[0] == pytest.approx(total)
    assert 'Cash result' not in without.cum_pnl  # no interest, no foreign cash
