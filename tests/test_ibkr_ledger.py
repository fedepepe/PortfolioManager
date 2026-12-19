# The ledger of an Interactive Brokers account from Flex reports in IBKR's format: a CHF account converting CHF to USD,
# buying a US instrument, receiving a dividend with withholding tax, interest and a fee; its backtest NAV worked out by
# hand, the rows kept once across overlapping reports
import logging

import pandas as pd
import pytest

import portfolio_manager.analytics.performance as performance
import portfolio_manager.backtest.workflows as workflows
import portfolio_manager.storage.queries as sql
from portfolio_manager.backtest.workflows import backtest_ledger
from portfolio_manager.brokers.ibkr.adapter import IbkrAdapter
from portfolio_manager.brokers.ibkr.ledger import ibkr_ledger, ibkr_nav, parse_time, product_type, report_rows
from portfolio_manager.brokers.ledger import CashKind
from portfolio_manager.config.accounts import Brokers, add_account
from portfolio_manager.dashboard.portfolio_data import AllocationRiskLabels, PortfolioData

DAYS = ['20260102', '20260105', '20260106', '20260107', '20260108']
USD_CHF = dict(zip(DAYS, ['0.88', '0.88', '0.879', '0.885', '0.89'], strict=True))
FUND = '1001'  # IBKR contract id of the US instrument


def row(tag: str, **attributes) -> str:
    return f'<{tag} ' + ' '.join(f'{k}="{v}"' for k, v in attributes.items()) + ' />'


def statement(day: str, sections: dict[str, list[str]]) -> str:
    body = ''.join(f'<{name}>{"".join(rows)}</{name}>' for name, rows in sections.items())
    return f'<FlexStatement accountId="U0000000" fromDate="{day}" toDate="{day}">{body}</FlexStatement>'


def report(statements: list[str]) -> str:
    body = ''.join(statements)
    return f'<FlexQueryResponse><FlexStatements count="{len(statements)}">{body}</FlexStatements></FlexQueryResponse>'


CONVERSION = row(
    'Trade', assetCategory='CASH', symbol='USD.CHF', currency='CHF', quantity='5000', proceeds='-4400',
    ibCommission='-2', ibCommissionCurrency='CHF', tradeDate='20260106', dateTime='20260106;093000',
    transactionID='T1', levelOfDetail='EXECUTION',
)  # fmt: skip
PURCHASE = row(
    'Trade', assetCategory='STK', symbol='VOO', conid=FUND, currency='USD', quantity='10', tradePrice='400',
    proceeds='-4000', ibCommission='-1', ibCommissionCurrency='USD', taxes='0', tradeDate='20260106',
    dateTime='20260106;100000', transactionID='T2', levelOfDetail='EXECUTION',
)  # fmt: skip
PURCHASE_ORDER = row(  # the order summing the executions up: left out
    'Trade', assetCategory='STK', symbol='VOO', conid=FUND, currency='USD', quantity='10', tradePrice='400',
    proceeds='-4000', ibCommission='-1', tradeDate='20260106', dateTime='20260106;100000', levelOfDetail='ORDER',
)  # fmt: skip


def cash(type_: str, currency: str, amount: str, when: str, transaction: str, conid: str = '') -> str:
    return row(
        'CashTransaction', type=type_, currency=currency, amount=amount, dateTime=when, conid=conid,
        transactionID=transaction, levelOfDetail='DETAIL',
    )  # fmt: skip


def day_sections(day: str) -> dict[str, list[str]]:
    rates = [row('ConversionRate', reportDate=day, fromCurrency='USD', toCurrency='CHF', rate=USD_CHF[day])]
    rates.append(row('ConversionRate', reportDate=day, fromCurrency='EUR', toCurrency='CHF', rate='0.93'))
    sections = {'EquitySummaryInBase': [row('EquitySummaryByReportDateInBase', reportDate=day, total='0')]}
    sections['ConversionRates'] = rates
    sections['SecuritiesInfo'] = [row('SecurityInfo', assetCategory='STK', symbol='VOO', conid=FUND, currency='USD')]
    mark = {'20260106': '401', '20260107': '410', '20260108': '405'}.get(day)
    if mark:
        sections['OpenPositions'] = [
            row('OpenPosition', reportDate=day, conid=FUND, assetCategory='STK', markPrice=mark, position='10')
        ]
    if day == '20260105':
        sections['CashTransactions'] = [cash('Deposits/Withdrawals', 'CHF', '10000', '20260105', 'C1')]
    if day == '20260106':
        sections['Trades'] = [CONVERSION, PURCHASE, PURCHASE_ORDER]
    if day == '20260108':
        sections['CashTransactions'] = [
            cash('Dividends', 'USD', '20', '20260108', 'C2', FUND),
            cash('Withholding Tax', 'USD', '-3', '20260108', 'C3', FUND),
            cash('Broker Interest Received', 'CHF', '1.5', '20260108', 'C4'),
            cash('Other Fees', 'USD', '-0.5', '20260108', 'C5'),
        ]
    return sections


@pytest.fixture
def account(temp_db):
    account = add_account('IBKR CHF', Brokers.IBKR, currency='CHF')
    # two overlapping reports: the days 6 and 7 January in both
    first = report([statement(day, day_sections(day)) for day in DAYS[:4]])
    second = report([statement(day, day_sections(day)) for day in DAYS[2:]])
    sql.save_ibkr_flex_report(account.name, pd.Timestamp(DAYS[0]).date(), pd.Timestamp(DAYS[3]).date(), first)
    sql.save_ibkr_flex_report(account.name, pd.Timestamp(DAYS[2]).date(), pd.Timestamp(DAYS[4]).date(), second)
    return account


def test_the_ledger_of_the_reports(account):
    ledger = ibkr_ledger(account)
    trade = ledger.trades.iloc[0]
    assert len(ledger.trades) == 1  # the order and the repeated execution left out
    assert (trade['instrument'], trade['units'], trade['currency'], trade['amount'], trade['fees']) == (
        1001,
        10.0,
        'USD',
        -4000.0,
        -1.0,
    )
    assert ledger.trades.index[0] == pd.Timestamp('2026-01-06 10:00')
    assert ledger.instruments.loc[1001].to_dict() == {'symbol': 'VOO', 'currency': 'USD'}
    kinds = ledger.cash.groupby('kind')['amount'].sum().to_dict()
    assert kinds == {
        CashKind.DEPOSIT: 10000.0,
        CashKind.DIVIDEND: 17.0,
        CashKind.INTEREST: 1.5,
        CashKind.OTHER_ACCOUNT_COST: -0.5,
        CashKind.CONVERSION: 5000.0 - 4400.0 - 2.0,
    }
    legs = ledger.cash_of(CashKind.CONVERSION)
    assert legs[['currency', 'amount']].values.tolist() == [['USD', 5000.0], ['CHF', -4400.0], ['CHF', -2.0]]
    assert (ledger.cash_of(CashKind.DIVIDEND)['instrument'] == 1001).all()
    assert ledger.prices[1001].dropna().to_dict() == {
        pd.Timestamp('2026-01-06'): 401.0,
        pd.Timestamp('2026-01-07'): 410.0,
        pd.Timestamp('2026-01-08'): 405.0,
    }
    assert ledger.fx_rates.loc['2026-01-07', 'USD/CHF'] == 0.885 and (ledger.fx_rates['CHF/CHF'] == 1.0).all()


def test_the_backtest_nav_worked_out_by_hand(account):
    data = backtest_ledger(account, ibkr_ledger(account))
    nav = data.nav.iloc[:, 0] if isinstance(data.nav, pd.DataFrame) else data.nav
    expected = {
        '2026-01-02': 10000.0,  # the deposit before the first trade, on the first day
        '2026-01-05': 10000.0,
        # 5598 CHF (10000 - 4400 - 2), 999 USD (5000 - 4000 - 1), 10 units at 401 USD; 0.879 CHF per USD
        '2026-01-06': 5598.0 + 999 * 0.879 + 10 * 401 * 0.879,
        '2026-01-07': 5598.0 + 999 * 0.885 + 10 * 410 * 0.885,
        # dividend 20 - 3 withheld, fee -0.5 USD: 1015.5 USD; interest 1.5 CHF
        '2026-01-08': 5599.5 + 1015.5 * 0.89 + 10 * 405 * 0.89,
    }
    assert nav.round(6).to_dict() == {pd.Timestamp(d): round(v, 6) for d, v in expected.items()}


def test_an_account_without_trades_starts_from_its_first_deposit(temp_db):
    account = add_account('IBKR CHF', Brokers.IBKR, currency='CHF')
    days = [statement(day, {k: v for k, v in day_sections(day).items() if k != 'Trades'}) for day in DAYS[:3]]
    sql.save_ibkr_flex_report(account.name, pd.Timestamp(DAYS[0]).date(), pd.Timestamp(DAYS[2]).date(), report(days))
    data = backtest_ledger(account, ibkr_ledger(account))
    nav = data.nav.iloc[:, 0] if isinstance(data.nav, pd.DataFrame) else data.nav
    assert nav.to_dict() == {pd.Timestamp('2026-01-05'): 10000.0, pd.Timestamp('2026-01-06'): 10000.0}


def test_unknown_cash_transactions_are_costs_with_a_warning(temp_db, caplog):
    account = add_account('IBKR CHF', Brokers.IBKR, currency='CHF')
    sections = day_sections('20260105')
    sections['CashTransactions'].append(cash('Some New Type', 'CHF', '-1', '20260105', 'C9'))
    sql.save_ibkr_flex_report(
        account.name, pd.Timestamp('2026-01-05').date(), pd.Timestamp('2026-01-05').date(),
        report([statement('20260105', sections)]),
    )  # fmt: skip
    with caplog.at_level(logging.WARNING):
        ledger = ibkr_ledger(account)
    assert ledger.cash_of(CashKind.OTHER_ACCOUNT_COST)['amount'].tolist() == [-1.0]
    assert 'Some New Type' in caplog.text


def test_ibkr_nav_and_times(account):
    assert len(ibkr_nav(account)) == len(DAYS)
    assert parse_time('20261211;093015') == pd.Timestamp('2026-12-11 09:30:15')
    assert parse_time('20261211') == pd.Timestamp('2026-12-11')
    rows = report_rows([report([statement('20260106', {'Trades': [PURCHASE, PURCHASE]})])])
    assert len(rows['Trade']) == 1  # the same transaction once


def test_the_instruments_of_the_reports(account):
    details = IbkrAdapter().instruments(account)
    assert details.loc[1001].to_dict() == {
        'name': None, 'symbol': 'VOO', 'isin': None, 'currency': 'USD', 'product_type': 'STOCK',
    }  # fmt: skip
    assert product_type({'assetCategory': 'STK', 'subCategory': 'ETF'}) == 'ETF'


def test_the_portfolio_page_data_of_an_ibkr_account(account, tmp_path, monkeypatch):
    monkeypatch.setattr(workflows, 'DATA_DIR', str(tmp_path / 'data'))
    monkeypatch.setattr(performance, 'RESULTS_DIR', str(tmp_path / 'results'))
    data = workflows.backtest_portfolio_account(account)
    performance.compute_portfolio_performance(account=account, hist_portfolio_data=data, hist_benchmark_data=data)
    page_data = PortfolioData(account)
    allocation = page_data.alloc_risk_df[AllocationRiskLabels.ALLOCATION]
    assert list(allocation.index) == [1001, 'Cash'] and allocation.sum() == pytest.approx(1.0)
    assert page_data.alloc_risk_df.loc[1001, AllocationRiskLabels.SYMBOL] == 'VOO'
