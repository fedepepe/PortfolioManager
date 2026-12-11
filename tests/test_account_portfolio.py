import pandas as pd
import pytest

from portfolio_manager.backtest.account_portfolio import AccountPortfolio
from portfolio_manager.brokers.degiro.ledger import trade_units
from portfolio_manager.brokers.degiro.transactions import TxHistFields as F


def test_trades_change_units_and_cash():
    pf = AccountPortfolio(tickers=[1, 2], base_currency='CHF', initial_cash_balance=10_000.0)
    amounts, fees = [-250.0, -1970.0, 110.0], [-1.0, -1.0, -1.0]  # two purchases, a sale
    pf.rebalance(
        trades=pd.DataFrame(
            {
                'instrument': [1, 2, 1],
                'units': [10.0, 20.0, -4.0],
                'currency': 'CHF',
                'amount': amounts,
                'fees': fees,
                'amount_base': amounts,
                'fees_base': fees,
            }
        )
    )
    assert pf.current_units.tolist() == [6.0, 20.0]
    assert pf.txn_values.tolist() == [-140.0, -1970.0]
    assert pf.get_current_cash_balance() == pytest.approx(10_000.0 - 250.0 - 1970.0 + 110.0 - 3.0)


def test_degiro_trade_units():
    tx = pd.DataFrame(
        {
            F.quantity: [10, 3, 2000],
            F.price: [25.0, 33.333, 98.5],
            F.total: [-250.0, -100.0, -1970.0],
        }
    )
    units = trade_units(tx)
    assert units[0] == 10  # stock: quantity x price = total
    assert units[1] == 3  # rounded total: units still equal the quantity
    assert units[2] == pytest.approx(1970.0 / 98.5)  # bond quoted in % of the nominal: units from the total
