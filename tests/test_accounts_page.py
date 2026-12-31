import json

import pytest

import portfolio_manager.analytics.performance as performance
import portfolio_manager.backtest.workflows as workflows
import portfolio_manager.brokers.degiro.connection as connection
import portfolio_manager.dashboard.accounts_page as accounts_page
import portfolio_manager.dashboard.portfolio_page as portfolio_page
import portfolio_manager.storage.tables as tables
from portfolio_manager.config.accounts import Account, Brokers, add_account, get_account, list_accounts
from portfolio_manager.dashboard.app import app
from tests.test_connection import FakeConnection


@pytest.fixture
def client(temp_db, tmp_path, monkeypatch):
    # temporary database, data, results and Parquet folders: no saved data of the project is read
    monkeypatch.setattr(workflows, 'DATA_DIR', str(tmp_path / 'data'))
    monkeypatch.setattr(performance, 'RESULTS_DIR', str(tmp_path / 'results'))
    monkeypatch.setattr(tables, 'DERIVED_DIR', str(tmp_path / 'data' / 'derived'))
    return app.server.test_client()


def call(client, output: str, inputs: dict, states: dict | None = None) -> dict:
    # one callback, as the browser calls it: {component id.property: value}
    deps = client.get('/_dash-dependencies').get_json()
    dep = next(d for d in deps if output in d['output'])
    outputs = [o.split('.') for o in dep['output'].strip('.').split('...')]
    payload = {
        'output': dep['output'],
        'outputs': [{'id': i, 'property': p.split('@')[0]} for i, p in outputs]
        if len(outputs) > 1
        else {'id': outputs[0][0], 'property': outputs[0][1]},
        'inputs': [dict(i, value=inputs.get(f'{i["id"]}.{i["property"]}')) for i in dep['inputs']],
        'state': [dict(s, value=(states or {}).get(f'{s["id"]}.{s["property"]}')) for s in dep.get('state', [])],
        'changedPropIds': list(inputs),
    }
    response = client.post('/_dash-update-component', data=json.dumps(payload), content_type='application/json')
    assert response.status_code == 200, response.data[:500]
    return response.get_json()['response']


def show(client, inputs: dict, states: dict | None = None) -> dict:
    # the sidebar's switch: the pages built (page -> layout) and the one shown
    response = call(client, 'page-portfolio.children', inputs, states)
    built = {k.removeprefix('page-'): v['children'] for k, v in response.items() if 'children' in v}
    shown = [k.removeprefix('page-') for k, v in response.items() if v.get('style') == {}]
    return {'built': built, 'shown': shown[0], 'record': response['store-pages']['data']}


def test_without_accounts_the_page_asks_to_add_one(client):
    page = json.dumps(show(client, {'button-portfolio.n_clicks': 1})['built']['accounts'])
    assert 'dropdown-new-account-broker' in page and 'input-new-account-name' in page and 'Add account' in page


def add(client, name):
    return call(
        client,
        'add-account-status.children',
        {'button-add-account.n_clicks': 1},
        {'dropdown-new-account-broker.value': 'Degiro', 'input-new-account-name.value': name},
    )


def test_added_account_and_where_its_credentials_go(client):
    response = add(client, 'Portfolio USD')
    assert 'credentials/portfolio_usd.json' in json.dumps(response['add-account-status'])
    assert response['store-account']['data'] == 'Portfolio USD'
    assert list_accounts() == [Account('Portfolio USD', Brokers.DEGIRO, 'portfolio_usd.json')]


@pytest.mark.parametrize('name', ['', 'Portfolio USD'])
def test_account_that_cannot_be_added_shows_the_error(client, name):
    add(client, 'Portfolio USD')
    response = add(client, name)
    assert 'danger' in json.dumps(response['add-account-status'])
    assert 'store-account' not in response  # the selected account is kept
    assert len(list_accounts()) == 1


def test_added_account_is_listed_with_a_connect_button(client):
    response = add(client, 'Portfolio USD')
    listed = json.dumps(response['accounts-list'])
    assert 'Portfolio USD' in listed and 'not connected' in listed and 'button-connect' in listed
    assert 'missing' in listed  # no credentials file yet


def connect(client, account_name: str) -> str:
    # the Connect button of one account (pattern-matching ids), as the browser calls it
    deps = client.get('/_dash-dependencies').get_json()
    dep = next(d for d in deps if 'account-row' in d['output'])
    button = {'type': 'button-connect', 'account': account_name}
    payload = {
        'output': dep['output'],
        'outputs': {'id': {'type': 'account-row', 'account': account_name}, 'property': 'children'},
        'inputs': [{'id': button, 'property': 'n_clicks', 'value': 1}],
        'state': [],
        'changedPropIds': [json.dumps(button, sort_keys=True, separators=(',', ':')) + '.n_clicks'],
    }
    response = client.post('/_dash-update-component', data=json.dumps(payload), content_type='application/json')
    assert response.status_code == 200, response.data[:500]
    return json.dumps(response.get_json()['response'])


@pytest.fixture
def credentials_found(monkeypatch):
    monkeypatch.setattr(accounts_page, 'has_credentials', lambda account: True)


def test_connect_saves_the_currency_and_shows_the_benchmark(client, credentials_found, monkeypatch):
    monkeypatch.setattr(
        accounts_page, 'connect_account', lambda account: connection.connect_account(account, conn=FakeConnection())
    )
    add_account('Portfolio CHF', Brokers.DEGIRO)
    row = connect(client, 'Portfolio CHF')
    assert 'Connected: base currency CHF' in row and '60% IWDC' in row and 'press Update' in row
    assert get_account('Portfolio CHF').currency == 'CHF'
    assert 'button-connect' not in row  # connected: no button any more


def test_connect_without_credentials_file(client):
    add_account('Portfolio CHF', Brokers.DEGIRO)
    row = connect(client, 'Portfolio CHF')
    assert 'credentials/portfolio_chf.json not found' in row and get_account('Portfolio CHF').currency is None


def test_failed_connection_shows_the_error_without_secrets(client, credentials_found, monkeypatch):
    def failing(account):
        raise ConnectionError('400 for url: https://trader.degiro.nl/x;jsessionid=SECRET1.p_2')

    monkeypatch.setattr(accounts_page, 'connect_account', failing)
    add_account('Portfolio CHF', Brokers.DEGIRO)
    row = connect(client, 'Portfolio CHF')
    assert 'Not connected' in row and 'jsessionid=<hidden>' in row and 'SECRET1' not in row


def test_start_up_shows_the_accounts_page_while_the_account_is_not_connected(client):
    add_account('Portfolio CHF', Brokers.DEGIRO)
    assert 'accounts-list' in json.dumps(show(client, {})['built']['accounts'])
    # the Portfolio button shows the Portfolio page, with a message
    assert 'dropdown-portfolio' in json.dumps(show(client, {'button-portfolio.n_clicks': 1})['built']['portfolio'])


def test_a_page_is_kept_in_the_browser_and_built_again_only_when_its_data_changed(client, monkeypatch):
    from portfolio_manager.analytics.price_updates import UPDATER

    add_account('Portfolio CHF', Brokers.DEGIRO, currency='CHF')
    add_account('Portfolio EUR', Brokers.DEGIRO, currency='EUR')
    chf = {'store-account.data': 'Portfolio CHF'}
    first = show(client, {'button-markets.n_clicks': 1}, chf)
    assert first['shown'] == 'markets' and list(first['built']) == ['markets']
    # the Portfolio page: built at its first visit, then only shown again
    portfolio = show(client, {'button-portfolio.n_clicks': 1}, {**chf, 'store-pages.data': first['record']})
    assert list(portfolio['built']) == ['portfolio'] and portfolio['record']['portfolio'] == ['Portfolio CHF']
    record = portfolio['record']
    again = show(client, {'button-markets.n_clicks': 2}, {**chf, 'store-pages.data': record})
    assert again['shown'] == 'markets' and again['built'] == {}  # nothing built: the kept page is shown
    # new closes stored in the background: Markets built again; another account: the Portfolio page built again
    monkeypatch.setattr(UPDATER, 'prices_version', UPDATER.prices_version + 1)
    assert list(show(client, {'button-markets.n_clicks': 3}, {**chf, 'store-pages.data': record})['built']) == [
        'markets'
    ]
    eur = {'store-account.data': 'Portfolio EUR', 'store-pages.data': record}
    assert 'Portfolio EUR' in json.dumps(show(client, {'button-portfolio.n_clicks': 2}, eur)['built']['portfolio'])
    # the account changed on the Portfolio page itself: the kept page already shows it
    assert call(
        client, 'store-pages.data', {'dropdown-portfolio.value': 'Portfolio EUR'}, {'store-pages.data': record}
    )['store-pages']['data']['portfolio'] == ['Portfolio EUR']
    # the Accounts page: built at each visit, the others emptied (built again at their next visit)
    accounts = show(client, {'button-accounts.n_clicks': 1}, {**chf, 'store-pages.data': record})
    assert accounts['shown'] == 'accounts' and accounts['record'] == {}
    assert accounts['built']['portfolio'] == [] and 'accounts-list' in json.dumps(accounts['built']['accounts'])


def render(client, output: str, dropdown: str, account_name: str) -> dict:
    return call(client, output, {f'{dropdown}.value': account_name})


@pytest.mark.parametrize(
    ('currency', 'message', 'update_disabled'),
    [(None, 'is not connected yet', True), ('CHF', 'No data yet for Portfolio CHF: press Update', False)],
)
def test_portfolio_page_without_data(client, currency, message, update_disabled):
    add_account('Portfolio CHF', Brokers.DEGIRO, currency=currency)
    portfolio = render(client, 'fig_comp.figure', 'dropdown-portfolio', 'Portfolio CHF')
    assert message in json.dumps(portfolio['portfolio-message'])
    assert portfolio['portfolio-figures']['style'] == {'display': 'none'}
    assert portfolio['button-update']['disabled'] is update_disabled


def test_failed_update_is_shown_next_to_the_button(client, monkeypatch):
    def failing(account):
        raise FileNotFoundError('credentials/portfolio_chf.json')

    monkeypatch.setattr(portfolio_page, 'update_account', failing)
    add_account('Portfolio CHF', Brokers.DEGIRO, currency='CHF')
    response = call(
        client, 'store-data-version.data', {'button-update.n_clicks': 1}, {'dropdown-portfolio.value': 'Portfolio CHF'}
    )
    assert 'Not updated: credentials/portfolio_chf.json' in json.dumps(response['update-status'])
    assert 'store-data-version' not in response  # the figures are not redrawn


def test_update_time_of_the_selected_account(client, monkeypatch):
    import datetime as dt

    import portfolio_manager.dashboard.data_service as service

    account = add_account('Portfolio CHF', Brokers.DEGIRO, currency='CHF')
    now = dt.datetime(2026, 11, 21, 18, 0)
    monkeypatch.setattr(service, 'tables_version', lambda folder: 0.0)
    assert service.last_update_text(account, now) == ''  # never updated
    monkeypatch.setattr(service, 'tables_version', lambda folder: dt.datetime(2026, 11, 21, 9, 5).timestamp())
    assert service.last_update_text(account, now) == 'Updated today at 09:05'
    monkeypatch.setattr(service, 'tables_version', lambda folder: dt.datetime(2026, 11, 20, 18, 42).timestamp())
    assert service.last_update_text(account, now) == 'Updated on Fri 20 Nov at 18:42'
    # an account without data shows none (not the time of the account shown before)
    monkeypatch.setattr(service, 'tables_version', lambda folder: 0.0)
    page = render(client, 'fig_comp.figure', 'dropdown-portfolio', 'Portfolio CHF')
    assert page['update-status']['children'] == ''


def test_a_second_connection_of_the_same_account_is_refused_while_one_runs(client, credentials_found, monkeypatch):
    nested = []

    def slow_connection(account):
        nested.append(connect(client, account.name))  # e.g. a click in another tab, while this one runs
        return connection.connect_account(account, conn=FakeConnection())

    monkeypatch.setattr(accounts_page, 'connect_account', slow_connection)
    add_account('Portfolio CHF', Brokers.DEGIRO)
    row = connect(client, 'Portfolio CHF')
    assert 'running already' in nested[0] and 'Connected: base currency CHF' in row


def test_a_failed_connection_can_be_tried_again(client, credentials_found, monkeypatch):
    def failing(account):
        raise ConnectionError('no network')

    monkeypatch.setattr(accounts_page, 'connect_account', failing)
    add_account('Portfolio CHF', Brokers.DEGIRO)
    assert 'Not connected' in connect(client, 'Portfolio CHF')
    assert 'Not connected' in connect(client, 'Portfolio CHF')  # not refused as running


def test_connecting_shows_its_progress_in_the_browser(client):
    add_account('IBKR CHF', Brokers.IBKR)
    listed = json.dumps(add(client, 'Portfolio USD')['accounts-list'])
    assert 'connect-progress' in listed and 'IBKR prepares the report' in listed
    deps = client.get('/_dash-dependencies').get_json()
    # the callback showing the progress at the click runs in the browser, before the connection
    assert any('connect-progress' in d['output'] and 'button-connect' in d['output'] for d in deps)


def test_the_time_of_the_last_update_follows_the_day_while_the_page_stays_open(client, monkeypatch):
    import datetime as dt

    from dash.exceptions import PreventUpdate

    import portfolio_manager.dashboard.data_service as service
    import portfolio_manager.market_data.freshness as freshness

    add_account('Portfolio CHF', Brokers.DEGIRO, currency='CHF')
    updated = dt.datetime(2026, 12, 29, 18, 10)
    monkeypatch.setattr(service, 'tables_version', lambda folder: updated.timestamp())
    monkeypatch.setattr(portfolio_page, 'missing_data', lambda account, hint: None)  # saved data
    clock = {'now': dt.datetime(2026, 12, 29, 23, 59)}

    class Clock(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return clock['now']

    monkeypatch.setattr(service, 'datetime', Clock)
    monkeypatch.setattr(freshness, 'datetime', Clock)  # when the prices of a day are final
    color, title, label = portfolio_page.update_status(get_account('Portfolio CHF'))
    assert label == 'Updated today at 18:10' and color == portfolio_page.UPDATE_COLOR
    with pytest.raises(PreventUpdate):  # nothing changed: nothing redrawn
        portfolio_page.refresh_update_status(1, 'Portfolio CHF', color, title, label, False)
    clock['now'] = dt.datetime(2026, 12, 30, 0, 1)  # after midnight
    refreshed = portfolio_page.refresh_update_status(2, 'Portfolio CHF', color, title, label, False)
    assert refreshed[2] == 'Updated on Tue 29 Dec at 18:10'
    clock['now'] = dt.datetime(2026, 12, 30, 8, 1)  # the prices of 29 Dec are final: Update turns orange
    refreshed = portfolio_page.refresh_update_status(3, 'Portfolio CHF', *refreshed, False)
    assert refreshed[0] == portfolio_page.UPDATE_AVAILABLE_COLOR and 'Tue 29 Dec' in refreshed[1]
    failed = {'type': 'Span', 'props': {'children': 'Not updated: no connection'}}
    with pytest.raises(PreventUpdate):  # a failed update stays shown
        portfolio_page.refresh_update_status(4, 'Portfolio CHF', color, title, failed, False)


def test_update_is_disabled_while_the_update_runs(client):
    # the browser disables the button when the update starts and enables it again when it ends
    deps = app.server.test_client().get('/_dash-dependencies').get_json()
    update = next(d for d in deps if 'store-data-version.data' in d['output'])
    assert update['running'] == {
        'running': {'button-update.disabled': True, 'update-step-refresh.disabled': False},
        'runningOff': {'button-update.disabled': False, 'update-step-refresh.disabled': True},
    }


def test_the_steps_of_an_update_are_shown_while_it_runs(client, monkeypatch):
    from dash.exceptions import PreventUpdate

    import portfolio_manager.brokers.degiro.adapter as degiro
    import portfolio_manager.dashboard.data_service as service
    from portfolio_manager.utils.progress import current_step

    # the steps of a Degiro download, in order
    seen = []
    downloads = ['get_degiro_connection', 'fetch_tx_history', 'fetch_portfolio_products_info']
    downloads += ['fetch_account_movements', 'fetch_account_charts']
    for name in downloads:
        monkeypatch.setattr(degiro, name, lambda *args, **kwargs: seen.append(current_step()))
    monkeypatch.setattr(degiro, 'connect_account', lambda account, conn: account)
    account = add_account('Portfolio CHF', Brokers.DEGIRO, currency='CHF')
    monkeypatch.setattr(service, 'refresh_account', lambda account: degiro.DegiroAdapter().update(account))
    service.update_account(account)
    assert seen == [
        'Connecting to Degiro…',
        'Downloading transactions…',
        'Downloading product details…',
        'Downloading cash movements…',
        'Downloading Degiro prices and exchange rates…',
    ]
    assert current_step() is None  # none after the update
    # next to Update, with a spinner, only when it changed
    monkeypatch.setattr(portfolio_page, 'current_step', lambda: 'Backtesting the portfolio…')
    shown = portfolio_page.show_update_step(1, 'Updated today at 18:10')
    assert shown[-1] == 'Backtesting the portfolio…'
    with pytest.raises(PreventUpdate):
        portfolio_page.show_update_step(2, [{'type': 'Spinner'}, 'Backtesting the portfolio…'])
    monkeypatch.setattr(portfolio_page, 'current_step', lambda: None)
    with pytest.raises(PreventUpdate):
        portfolio_page.show_update_step(3, shown)


def test_the_stored_records_are_read_under_their_own_step(monkeypatch):
    # not under the step before (e.g. the last download)
    from portfolio_manager.utils.progress import current_step, tracking_steps

    seen = []

    class Adapter:
        def ledger(self, account):
            seen.append(current_step())
            raise LookupError('stop here')

    monkeypatch.setattr(workflows, 'broker_adapter', lambda account: Adapter())
    with tracking_steps('Portfolio CHF'), pytest.raises(LookupError):
        workflows.backtest_portfolio_account(account=None)
    assert seen == ['Reading the stored records…']


def test_the_duration_of_each_step_of_an_update_is_logged(monkeypatch, caplog):
    import logging

    import portfolio_manager.utils.progress as progress

    clock = iter([0.0, 2.0, 16.2, 21.0, 23.5])
    monkeypatch.setattr(progress.time, 'monotonic', lambda: next(clock))
    progress.report_step('Ignored…')  # outside an update: neither shown nor logged
    assert progress.current_step() is None
    with caplog.at_level(logging.INFO, logger=progress.__name__), progress.tracking_steps('Portfolio CHF'):
        progress.report_step('Connecting to Degiro…')  # 2.0
        progress.report_step('Downloading transactions…')  # 16.2
        progress.report_step('Downloading cash movements…')  # 21.0
    assert [r.getMessage() for r in caplog.records] == [
        'Update of Portfolio CHF: Connecting to Degiro… 14.2 s',
        'Update of Portfolio CHF: Downloading transactions… 4.8 s',
        'Update of Portfolio CHF: Downloading cash movements… 2.5 s',
        'Update of Portfolio CHF done in 23.5 s',
    ]
    assert progress.current_step() is None


def test_a_click_during_the_update_of_the_same_account_does_not_repeat_it(client, monkeypatch):
    import threading

    import portfolio_manager.dashboard.data_service as service

    started, release, runs = threading.Event(), threading.Event(), []

    def refresh(account):
        runs.append(account.name)
        if len(runs) == 1:  # the first update runs until released
            started.set()
            release.wait(5)

    monkeypatch.setattr(service, 'refresh_account', refresh)
    chf = add_account('Portfolio CHF', Brokers.DEGIRO, currency='CHF')
    eur = add_account('Portfolio EUR', Brokers.DEGIRO, currency='EUR')
    first = threading.Thread(target=service.update_account, args=(chf,))
    first.start()
    assert started.wait(5)
    # a click on the same account (e.g. a page reloaded meanwhile) and one on another account, while it runs
    same = threading.Thread(target=service.update_account, args=(chf,))
    other = threading.Thread(target=service.update_account, args=(eur,))
    same.start()
    other.start()
    release.set()
    for thread in (first, same, other):
        thread.join(5)
    assert sorted(runs) == ['Portfolio CHF', 'Portfolio EUR']  # the same account not updated twice

    # after a failed update, a click waiting for it updates again
    runs.clear()
    started.clear()
    release.clear()

    def failing(account):
        runs.append(account.name)
        if len(runs) == 1:
            started.set()
            release.wait(5)
            raise ConnectionError('Degiro unavailable')

    monkeypatch.setattr(service, 'refresh_account', failing)
    first = threading.Thread(target=lambda: pytest.raises(ConnectionError, service.update_account, chf))
    first.start()
    assert started.wait(5)
    same = threading.Thread(target=service.update_account, args=(chf,))
    same.start()
    release.set()
    for thread in (first, same):
        thread.join(5)
    assert runs == ['Portfolio CHF', 'Portfolio CHF']
