import numpy as np
import pandas as pd
import pytest

from portfolio_manager.backtest.engine import _cost_basis
from portfolio_manager.backtest.workflows import backtest_ledger
from portfolio_manager.brokers.ledger import CASH_COLUMNS, TRADE_COLUMNS, AccountLedger, CashKind
from portfolio_manager.config.accounts import Account, Brokers

ACCOUNT = Account('Portfolio CHF', Brokers.DEGIRO, 'config.json', 'CHF')
DAYS = pd.bdate_range('2024-01-01', periods=12)


def test_average_cost_of_the_units_held():
    units = pd.DataFrame({'A': [0.0, 10.0, 5.0, 0.0, 8.0, 12.0]})
    flows = pd.DataFrame({'A': [0.0, -1001.0, 599.0, 450.0, -800.0, -500.0]})  # purchases: negative, with the fees
    # bought 10 (1001), half sold (the cost of half), all sold, 8 bought again (800), 4 more (500)
    assert _cost_basis(units, flows)['A'].tolist() == pytest.approx([0.0, 1001.0, 500.5, 0.0, 800.0, 1300.0])


def ledger() -> AccountLedger:
    # a CHF stock at 100: 10 bought for 1001, all sold for 1200, 8 bought again for 800; a dividend before the sale (10)
    # and one after the purchase again (40)
    trades = pd.DataFrame(
        [
            [DAYS[2], 1, 10.0, 'CHF', -1000.0, -1.0, -1000.0, -1.0],
            [DAYS[4], 1, -10.0, 'CHF', 1200.0, 0.0, 1200.0, 0.0],
            [DAYS[6], 1, 8.0, 'CHF', -800.0, 0.0, -800.0, 0.0],
        ],
        columns=TRADE_COLUMNS,
        index=[d + pd.Timedelta(hours=10) for d in (DAYS[2], DAYS[4], DAYS[6])],
    )

    def event(day, kind, amount, instrument=np.nan):
        return {
            'kind': kind,
            'value_date': day,
            'instrument': instrument,
            'currency': 'CHF',
            'amount': amount,
            'amount_base': np.nan,
            'booked': day + pd.Timedelta(hours=6),
        }

    cash = pd.DataFrame(
        [
            event(DAYS[0], CashKind.DEPOSIT, 2000.0),
            event(DAYS[3], CashKind.DIVIDEND, 10.0, instrument=1),
            event(DAYS[8], CashKind.DIVIDEND, 40.0, instrument=1),
        ]
    ).set_index('booked')[CASH_COLUMNS]
    return AccountLedger(
        trades=trades,
        cash=cash,
        instruments=pd.DataFrame({'symbol': ['CH1'], 'currency': ['CHF']}, index=[1]),
        prices=pd.DataFrame({1: 100.0}, index=DAYS),
        fx_rates=pd.DataFrame({'CHF/CHF': 1.0}, index=DAYS),
        cash_currencies=['CHF'],
    )


def test_dividend_yield_on_the_cost_of_the_units_held():
    data = backtest_ledger(ACCOUNT, ledger())
    # each dividend on the cost of the units held: the first 10, then the 8 bought again (not the sum of the trades)
    assert data.yield_dividends.loc['2024', 1].iloc[0] == pytest.approx(10.0 / 1001.0 + 40.0 / 800.0)
    assert data.dividend_currency_effects is None  # no foreign cash
