import logging

import pandas as pd
import pytest

from portfolio_manager.backtest.engine import OTHER_ACCOUNT_COSTS, backtest_portfolio
from portfolio_manager.backtest.workflows import fill_amount_base, first_day_on_or_after
from portfolio_manager.brokers.degiro.ledger import warn_unknown_movements
from portfolio_manager.config.accounts import Account, Brokers

DAYS = pd.bdate_range('2024-01-01', periods=10)


def flat_prices() -> pd.DataFrame:
    return pd.DataFrame({'A': 100.0}, index=DAYS)


def test_other_account_costs_lower_the_cash_and_the_return_unlike_deposits():
    costs = pd.DataFrame(  # a fee, a refund
        {'day': [DAYS[3], DAYS[6]], 'currency': 'USD', 'amount': [-25.0, 5.0], 'amount_base': [-25.0, 5.0]}
    )
    deposits = pd.DataFrame({'day': [DAYS[3]], 'currency': 'USD', 'amount': [1000.0], 'amount_base': [1000.0]})
    data = backtest_portfolio(
        name='costs',
        prices_df=flat_prices(),
        target_units=pd.DataFrame({'A': [50.0]}, index=[DAYS[0]]),  # bought on the first day, then held
        initial_cash_balance=10_000.0,
        deposits_df=deposits,
        other_account_costs_df=costs,
    )
    assert data.other_account_costs.tolist() == pytest.approx([0, 0, 0, -25, 0, 0, 5, 0, 0, 0])
    assert data.cum_pnl[OTHER_ACCOUNT_COSTS].iloc[-1] == pytest.approx(-20.0)
    # the instruments' PnLs, the other account costs and the deposits add up to the NAV
    total = data.cum_pnl.sum(axis=1, min_count=1).fillna(0.0)
    assert data.nav.iloc[-1] == pytest.approx(data.nav.iloc[0] + total.iloc[-1] + data.deposits.iloc[1:].sum())
    # flat prices: the deposit changes nothing in the return, the costs do
    assert data.cum_time_weighted_return.iloc[2] == pytest.approx(data.cum_time_weighted_return.iloc[1])
    assert data.cum_time_weighted_return.iloc[-1] < data.cum_time_weighted_return.iloc[2]
    # a backtest without other account costs has no such column
    plain = backtest_portfolio(name='plain', prices_df=flat_prices(), target_exp=[0.5])
    assert OTHER_ACCOUNT_COSTS not in plain.cum_pnl and plain.other_account_costs is None


def test_costs_on_backtest_days_in_the_base_currency():
    statement = pd.DataFrame(
        {
            'amount': [8.83, -2.50, -1.89],
            'currency': ['CHF', 'EUR', 'CHF'],
            # before the backtest, a Saturday, a day of the backtest (late evening)
            'value_date': [pd.Timestamp('2023-12-29'), pd.Timestamp('2024-01-06'), pd.Timestamp('2024-01-10 21:59')],
        }
    )
    fx = pd.DataFrame({'EUR/CHF': 0.94, 'CHF/CHF': 1.0}, index=DAYS)
    statement['amount_base'] = float('nan')
    statement['day'] = first_day_on_or_after(statement['value_date'], DAYS)
    fill_amount_base(statement, fx, 'CHF')
    assert statement['day'].tolist() == [DAYS[0], pd.Timestamp('2024-01-08'), pd.Timestamp('2024-01-10')]
    assert statement['amount_base'].tolist() == pytest.approx([8.83, -2.50 * 0.94, -1.89])


def test_unrecognized_statement_lines_are_reported(caplog):
    account = Account('Portfolio CHF', Brokers.DEGIRO, 'config.json', 'CHF')
    statement = pd.DataFrame(
        {
            'description': [
                'Deposito',
                'DEGIRO Costi di connessione 2026 (Xetra - XET)',
                'Nuova tassa',
                'Flatex Interest Income',
            ],
            'currency': ['CHF', 'EUR', 'CHF', 'CHF'],
            'change': [1000.0, -2.50, -7.0, 0.0],
        }
    )
    with caplog.at_level(logging.WARNING):
        warn_unknown_movements(account, statement)
    assert 'Nuova tassa CHF -7.00' in caplog.text and '1 statement lines not recognized' in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        warn_unknown_movements(account, statement.iloc[[0, 1, 3]])  # every line known: no warning
    assert caplog.text == ''


def test_backtest_saved_under_the_former_table_name(tmp_path, monkeypatch):
    # a backtest saved before the renaming (table 'account_costs') loads under the current name
    from portfolio_manager.backtest import workflows
    from portfolio_manager.storage.tables import save_tables

    monkeypatch.setattr(workflows, 'derived_folder', lambda kind, name: str(tmp_path / name))
    days = pd.bdate_range('2024-01-01', periods=3)
    costs = pd.Series([0.0, -2.5, 0.0], index=days, name='Account costs')
    save_tables(str(tmp_path / 'old'), {'nav': pd.Series(1.0, index=days), 'account_costs': costs})
    data = workflows.load_backtest_data('old')
    assert data.other_account_costs.tolist() == [0.0, -2.5, 0.0]
    assert workflows.load_backtest_data('old', fields=['other_account_costs']).other_account_costs is not None
