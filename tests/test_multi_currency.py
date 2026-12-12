import numpy as np
import pandas as pd
import pytest

from portfolio_manager.backtest.engine import CASH_RESULT, backtest_portfolio
from portfolio_manager.backtest.workflows import backtest_ledger
from portfolio_manager.brokers.ledger import CASH_COLUMNS, AccountLedger, CashKind
from portfolio_manager.config.accounts import Account, Brokers

ACCOUNT = Account('Portfolio CHF', Brokers.DEGIRO, 'config.json', 'CHF')
DAYS = pd.bdate_range('2024-01-01', periods=10)
USD_CHF = pd.Series(0.90, index=DAYS).where(DAYS < DAYS[5], 1.00)  # the dollar gains 0.10 CHF on the sixth day


def event(booked, kind, currency, amount, instrument=np.nan) -> dict:
    booked = pd.Timestamp(booked)
    return {
        'booked': booked,
        'kind': kind,
        'value_date': booked.normalize(),
        'instrument': instrument,
        'currency': currency,
        'amount': amount,
        'amount_base': np.nan,
    }


def usd_account_ledger() -> AccountLedger:
    """A CHF account keeping dollars: 5000 CHF and 100 USD deposited, 1000 CHF converted into 1100 USD (0.9091 CHF per
    dollar, the market at 0.90), 20 shares of a USD stock at 50 USD bought with dollars (1 USD fee), a 10 USD dividend
    kept in dollars.
    """
    trades = pd.DataFrame(
        {
            'day': [DAYS[2]],
            'instrument': [2],
            'units': [20.0],
            'currency': 'USD',
            'amount': [-1000.0],
            'fees': [-1.0],
            'amount_base': [np.nan],  # at the market rate of the day
            'fees_base': [np.nan],
        },
        index=[DAYS[2] + pd.Timedelta(hours=15)],
    )
    cash = pd.DataFrame(
        [
            event(DAYS[0] + pd.Timedelta(hours=9), CashKind.DEPOSIT, 'CHF', 5000.0),
            event(DAYS[0] + pd.Timedelta(hours=10), CashKind.DEPOSIT, 'USD', 100.0),
            event(DAYS[2] + pd.Timedelta(hours=12), CashKind.CONVERSION, 'CHF', -1000.0),
            event(DAYS[2] + pd.Timedelta(hours=12), CashKind.CONVERSION, 'USD', 1100.0),
            event(DAYS[3] + pd.Timedelta(hours=6), CashKind.DIVIDEND, 'USD', 10.0, instrument=2),
        ]
    ).set_index('booked')[CASH_COLUMNS]
    return AccountLedger(
        trades=trades,
        cash=cash,
        instruments=pd.DataFrame({'symbol': ['US2'], 'currency': ['USD']}, index=[2]),
        prices=pd.DataFrame({2: 50.0}, index=DAYS),
        fx_rates=pd.DataFrame({'USD/CHF': USD_CHF, 'CHF/CHF': 1.0}),
        cash_currencies=None,  # cash kept in every currency
    )


def test_foreign_cash_kept_and_valued_at_the_rates_of_the_day():
    data = backtest_ledger(ACCOUNT, usd_account_ledger())
    # 100 + 1100 - 1000 - 1 + 10 dollars; the CHF: 5000 - 1000
    assert data.cash_balances.iloc[-1].to_dict() == pytest.approx({'CHF': 4000.0, 'USD': 209.0})
    assert data.nav.index[0] == DAYS[0]  # two days before the first trade
    assert data.cash_balances.loc[DAYS[1], 'USD'] == 100.0  # the dollars deposited before the backtest
    assert data.deposits.loc[DAYS[0]] == pytest.approx(5000.0 + 100.0 * 0.90)  # on its first day, in CHF
    assert data.units['Cash'].iloc[-1] == pytest.approx(4000.0 + 209.0 * 1.00)  # all the cash, in CHF
    assert data.units['Cash'].loc[DAYS[2]] == pytest.approx(4000.0 + 199.0 * 0.90)  # the day before the dividend
    assert data.nav.iloc[-1] == pytest.approx(4000.0 + 209.0 + 20 * 50.0 * 1.00)
    assert data.dividends[2].sum() == pytest.approx(9.0)  # 10 USD at 0.90


def test_conversion_cost_and_currency_result():
    data = backtest_ledger(ACCOUNT, usd_account_ledger())
    # the conversion: 1100 dollars worth 990 CHF at the market for 1000 CHF paid, a cost of the account
    assert data.other_account_costs.loc[DAYS[2]] == pytest.approx(1100.0 * 0.90 - 1000.0)
    assert data.other_account_costs.drop(DAYS[2]).abs().max() == pytest.approx(0.0)
    # the currency result: the rise of the dollar on the dollars held the day before, only
    daily = data.cum_pnl[CASH_RESULT].diff().fillna(data.cum_pnl[CASH_RESULT])
    assert daily.loc[DAYS[5]] == pytest.approx(209.0 * (1.00 - 0.90))
    assert daily.drop(DAYS[5]).abs().max() == pytest.approx(0.0, abs=1e-9)
    # the instruments' PnLs (the stock's includes the rise of the dollar), the other account costs, the cash result and
    # the deposits add up to the change of the NAV
    total = data.cum_pnl.iloc[-1].sum() + data.deposits.iloc[1:].sum()
    assert data.nav.iloc[-1] - data.nav.iloc[0] == pytest.approx(total)
    assert data.cum_pnl[2].iloc[-1] == pytest.approx(20 * 50.0 * 1.00 - 900.0 - 0.90 + 9.0)


def test_account_keeping_its_base_currency_only_has_no_currency_result():
    ledger = usd_account_ledger()
    ledger.cash = ledger.cash[ledger.cash['kind'] != CashKind.CONVERSION]
    ledger.cash = ledger.cash[ledger.cash['currency'] == 'CHF']
    ledger.cash_currencies = ['CHF']  # the dollars of the trade are converted at once
    data = backtest_ledger(ACCOUNT, ledger)
    assert data.cash_balances is None and CASH_RESULT not in data.cum_pnl
    assert data.units['Cash'].iloc[-1] == pytest.approx(5000.0 - 900.0 - 0.90)


def test_simulated_portfolio_keeps_its_base_currency_only():
    deposits = pd.DataFrame({'day': [DAYS[3]], 'currency': 'EUR', 'amount': [100.0], 'amount_base': [95.0]})
    with pytest.raises(ValueError, match='keeps cash in USD only'):
        backtest_portfolio(
            name='simulated', prices_df=pd.DataFrame({'A': 1.0}, index=DAYS), target_exp=[0.5], deposits_df=deposits
        )


def test_rate_moves_on_the_dividends_cash():
    # the 10 dollars of the dividend, kept with 199 other dollars: the rise of the dollar on them is its own
    data = backtest_ledger(ACCOUNT, usd_account_ledger())
    assert data.dividend_currency_effects[2].sum() == pytest.approx(10.0 * (1.00 - 0.90))
    basis = 1000.0 * 0.90 + 1.0 * 0.90  # the 20 shares and their fee, at the market rate of the day
    assert data.yield_dividends.loc['2024', 2].iloc[0] == pytest.approx((9.0 + 1.0) / basis)


def test_dividend_sold_for_the_base_currency():
    # 100 dollars of dividends at 0.90; the dollar rises to 1.00; sold for 99 CHF (1 CHF less than the market)
    ledger = usd_account_ledger()
    ledger.trades.loc[:, ['currency', 'amount', 'fees', 'amount_base', 'fees_base']] = ['CHF', -900.0, 0.0, -900.0, 0.0]
    ledger.cash = pd.DataFrame(
        [
            event(DAYS[0] + pd.Timedelta(hours=9), CashKind.DEPOSIT, 'CHF', 1000.0),
            event(DAYS[3] + pd.Timedelta(hours=6), CashKind.DIVIDEND, 'USD', 100.0, instrument=2),
            event(DAYS[6] + pd.Timedelta(hours=5), CashKind.CONVERSION, 'USD', -100.0),
            event(DAYS[6] + pd.Timedelta(hours=5), CashKind.CONVERSION, 'CHF', 99.0),
        ]
    ).set_index('booked')[CASH_COLUMNS]
    data = backtest_ledger(ACCOUNT, ledger)
    assert data.dividends[2].sum() == pytest.approx(90.0)  # at the market rate of its day
    assert data.other_account_costs.sum() == pytest.approx(-1.0)  # the conversion
    assert data.cum_pnl[CASH_RESULT].iloc[-1] == pytest.approx(10.0)  # the rise of the dollar
    # both are the dividend's: with them, the 99 CHF received
    assert data.dividend_currency_effects[2].sum() == pytest.approx(10.0 - 1.0)
    assert data.yield_dividends.loc['2024', 2].iloc[0] == pytest.approx(99.0 / 900.0)
    assert data.cash_balances.iloc[-1].to_dict() == pytest.approx({'CHF': 1000.0 - 900.0 + 99.0, 'USD': 0.0})


def test_balances_emptied_are_zero():
    # amounts in cents leave a residue in binary floating point (0.1 + 0.2 - 0.3 is 5.55e-17): an emptied balance is 0
    ledger = usd_account_ledger()
    ledger.cash = pd.DataFrame(
        [
            event(DAYS[0] + pd.Timedelta(hours=9), CashKind.DEPOSIT, 'CHF', 5000.0),
            *(event(DAYS[3] + pd.Timedelta(hours=6), CashKind.DIVIDEND, 'USD', a, instrument=2) for a in (0.1, 0.2)),
            event(DAYS[4] + pd.Timedelta(hours=5), CashKind.CONVERSION, 'USD', -0.3),
            event(DAYS[4] + pd.Timedelta(hours=5), CashKind.CONVERSION, 'CHF', 0.27),
            event(DAYS[2] + pd.Timedelta(hours=12), CashKind.CONVERSION, 'CHF', -1000.0),
            event(DAYS[2] + pd.Timedelta(hours=12), CashKind.CONVERSION, 'USD', 1001.0),
        ]
    ).set_index('booked')[CASH_COLUMNS]
    data = backtest_ledger(ACCOUNT, ledger)
    assert data.cash_balances.loc[DAYS[4] :, 'USD'].eq(0.0).all()  # 1001 - 1000 - 1 (the trade), then 0.1 + 0.2 - 0.3
