# Interactive Brokers Flex Web Service: requests, waits and errors (a fake IBKR server), the periods downloaded, the
# saved reports, and the token kept out of messages
import json
from datetime import date

import pytest
import requests

import portfolio_manager.brokers.ibkr.adapter as adapter
import portfolio_manager.brokers.ibkr.flex as flex
import portfolio_manager.storage.queries as sql
from portfolio_manager.brokers.base import broker_adapter
from portfolio_manager.brokers.ibkr.adapter import IbkrAdapter, download_reports
from portfolio_manager.brokers.ibkr.flex import (
    FlexCredentials,
    FlexError,
    download_periods,
    download_report,
    flex_credentials,
    split_period,
    statement_info,
)
from portfolio_manager.config.accounts import Account, Brokers, add_account
from portfolio_manager.utils.logs import hide_secrets

TOKEN = '123456789012345678901234'
CREDENTIALS = FlexCredentials(TOKEN, '987654')


def report(from_date: str, to_date: str, currency: str = 'CHF', opened: str = '20250310') -> str:
    return (
        '<FlexQueryResponse queryName="PortfolioManager" type="AF"><FlexStatements count="1">'
        f'<FlexStatement accountId="U1234567" fromDate="{from_date}" toDate="{to_date}" period="" '
        'whenGenerated="20261219;101500">'
        f'<AccountInformation accountId="U1234567" currency="{currency}" dateOpened="{opened}" />'
        '</FlexStatement></FlexStatements></FlexQueryResponse>'
    )


def status(code: str | None = None, message: str = '', reference: str | None = None) -> str:
    if code is None:
        return (
            '<FlexStatementResponse timestamp="19 December, 2026 10:15 AM EST"><Status>Success</Status>'
            f'<ReferenceCode>{reference}</ReferenceCode><Url>https://example</Url></FlexStatementResponse>'
        )
    return (
        '<FlexStatementResponse timestamp="19 December, 2026 10:15 AM EST"><Status>Warn</Status>'
        f'<ErrorCode>{code}</ErrorCode><ErrorMessage>{message}</ErrorMessage></FlexStatementResponse>'
    )


class FakeResponse:
    def __init__(self, text: str):
        self.content = text.encode()

    def raise_for_status(self):
        pass


class FakeIbkr:
    """Answers SendRequest with a reference code, GetStatement with the given answers in turn."""

    def __init__(self, statements: list[str], send: str | None = None):
        self.statements, self.send = list(statements), send or status(reference='REF1')
        self.calls: list[tuple[str, dict]] = []

    def get(self, url, params=None, headers=None, timeout=None):
        endpoint = url.rsplit('/', 1)[-1]
        self.calls.append((endpoint, params, headers))
        return FakeResponse(self.send if endpoint == 'SendRequest' else self.statements.pop(0))


@pytest.fixture
def fake_ibkr(monkeypatch):
    def install(statements, send=None):
        server = FakeIbkr(statements, send)
        monkeypatch.setattr(flex.requests, 'get', server.get)
        return server

    return install


# THE REQUESTS
def test_a_report_is_fetched_after_ibkr_has_generated_it(fake_ibkr):
    xml = report('20260101', '20261218')
    server = fake_ibkr([status('1019', 'Statement generation in progress. Please try again shortly.'), xml])
    waits = []
    assert statement_info(download_report(CREDENTIALS, date(2026, 1, 1), date(2026, 12, 18), waits.append)) == {
        'currency': 'CHF',
        'date_opened': date(2025, 3, 10),
        'from_date': date(2026, 1, 1),
        'to_date': date(2026, 12, 18),
    }
    assert waits == [flex.RETRY_WAITS[0]]
    send, get, _ = (call[1] for call in server.calls)
    assert send == {'t': TOKEN, 'q': '987654', 'v': '3', 'fd': '20260101', 'td': '20261218'}
    assert get == {'t': TOKEN, 'q': 'REF1', 'v': '3'}
    assert server.calls[0][2]['User-Agent'].startswith('Python/')  # required by IBKR


def test_an_expired_token_is_explained_without_the_token(fake_ibkr):
    fake_ibkr([], send=status('1012', 'Token has expired.'))
    with pytest.raises(FlexError) as error:
        download_report(CREDENTIALS, date(2026, 1, 1), date(2026, 1, 31), lambda s: None)
    assert 'IBKR error 1012' in str(error.value) and 'generate a new one' in str(error.value)
    assert TOKEN not in str(error.value)


def test_ibkr_not_reached_without_the_token(monkeypatch):
    def unreachable(url, params=None, **kwargs):
        raise requests.ConnectionError(f'Max retries exceeded with url: {url}?t={params["t"]}&q=1&v=3')

    monkeypatch.setattr(flex.requests, 'get', unreachable)
    with pytest.raises(FlexError) as error:
        download_report(CREDENTIALS, date(2026, 1, 1), date(2026, 1, 31), lambda s: None)
    assert 'not reached' in str(error.value) and TOKEN not in str(error.value)


def test_waiting_gives_up_after_the_last_attempt(fake_ibkr):
    fake_ibkr([status('1019', 'in progress')] * (len(flex.RETRY_WAITS) + 1))
    waits = []
    with pytest.raises(FlexError, match='1019'):
        download_report(CREDENTIALS, date(2026, 1, 1), date(2026, 1, 31), waits.append)
    assert waits == flex.RETRY_WAITS


def test_a_request_covers_at_most_a_year():
    with pytest.raises(ValueError):
        download_report(CREDENTIALS, date(2025, 1, 1), date(2026, 1, 1))


def test_the_token_is_hidden():
    url = f'https://ndcdyn.interactivebrokers.com/AccountManagement/FlexWebService/SendRequest?t={TOKEN}&q=1&v=3'
    assert TOKEN not in hide_secrets(url) and 'q=1' in hide_secrets(url)
    assert TOKEN not in repr(CREDENTIALS)


def test_credentials_file(tmp_path):
    with pytest.raises(FlexError, match='missing'):
        flex_credentials('ibkr.json', folder=str(tmp_path))
    (tmp_path / 'ibkr.json').write_text(json.dumps({'token': TOKEN}))
    with pytest.raises(FlexError, match='query_id'):
        flex_credentials('ibkr.json', folder=str(tmp_path))
    (tmp_path / 'ibkr.json').write_text(json.dumps({'token': TOKEN, 'query_id': 987654}))
    assert flex_credentials('ibkr.json', folder=str(tmp_path)) == CREDENTIALS


# THE PERIODS
def test_periods_to_download():
    assert split_period(date(2024, 1, 1), date(2025, 6, 30)) == [
        (date(2024, 1, 1), date(2024, 12, 30)),
        (date(2024, 12, 31), date(2025, 6, 30)),
    ]
    assert download_periods([], date(2026, 12, 18), 7) == [(date(2025, 12, 19), date(2026, 12, 18))]
    saved = [(date(2025, 12, 19), date(2026, 12, 10))]
    assert download_periods(saved, date(2026, 12, 18), 7) == [(date(2026, 12, 3), date(2026, 12, 18))]


# THE ADAPTER
@pytest.fixture
def ibkr_account(temp_db, monkeypatch):
    requested = []

    def fake_download(credentials, from_date, to_date):
        requested.append((from_date, to_date))
        return report(f'{from_date:%Y%m%d}', f'{to_date:%Y%m%d}', opened='20250310')

    monkeypatch.setattr(adapter, 'flex_credentials', lambda file: CREDENTIALS)
    monkeypatch.setattr(adapter, 'download_report', fake_download)
    account = add_account('Portfolio IBKR', Brokers.IBKR)
    return account, requested


def test_the_first_download_goes_back_to_the_opening_then_only_new_days(ibkr_account):
    account, requested = ibkr_account
    assert download_reports(account, today=date(2026, 12, 19)) == 2
    assert requested == [(date(2025, 12, 19), date(2026, 12, 18)), (date(2025, 3, 10), date(2025, 12, 18))]
    assert sql.query_ibkr_flex_periods(account.name) == [
        (date(2025, 3, 10), date(2025, 12, 18)),
        (date(2025, 12, 19), date(2026, 12, 18)),
    ]
    requested.clear()
    assert download_reports(account, today=date(2026, 12, 23)) == 1
    assert requested == [(date(2026, 12, 11), date(2026, 12, 22))]


def test_connecting_saves_the_base_currency(ibkr_account):
    account, _ = ibkr_account
    assert broker_adapter(account).__class__ is IbkrAdapter
    connected = IbkrAdapter().connect(account)
    assert connected.currency == 'CHF'
    assert sql.query_accounts()[0]['currency'] == 'CHF' and sql.query_benchmark(account.name) is not None


def test_a_changed_base_currency_is_refused(ibkr_account):
    account, _ = ibkr_account
    with pytest.raises(ValueError, match='IBKR reports CHF'):
        IbkrAdapter().update(Account(account.name, Brokers.IBKR, account.credentials_file, currency='EUR'))


def test_the_ledger_is_not_available_yet(ibkr_account):
    account, _ = ibkr_account
    with pytest.raises(NotImplementedError):
        IbkrAdapter().ledger(account)


def test_the_accounts_page_asks_for_the_flex_token_and_query(ibkr_account):
    from portfolio_manager.dashboard.accounts_page import credentials_instructions

    account, _ = ibkr_account
    text = str(credentials_instructions(account))
    assert 'query_id' in text and 'Flex Web Service token' in text and 'password' not in text
