# Price alerts: the rule, their records, the monitor (fake clock, prices, Telegram and keep-awake), Telegram's errors
# without the token, and the Alerts page
import json
from datetime import date, datetime, timedelta

import pandas as pd
import pytest
import requests

import portfolio_manager.alerts.monitor as monitor_module
import portfolio_manager.alerts.telegram as telegram
import portfolio_manager.storage.queries as sql
from portfolio_manager.alerts.currency import PRICE_COLUMNS
from portfolio_manager.alerts.logon_task import install_script, quoted
from portfolio_manager.alerts.monitor import (
    GAPS_KEPT,
    MARKET_TIME_ZONE,
    POLL_EVERY,
    RUNNING_TIMEOUT,
    SWITCH_CHECK,
    AlertMonitor,
    alert_message,
    market_open,
    missing_closes,
    monitor_running,
    next_opening,
)
from portfolio_manager.alerts.rules import AlertKind, Breach, breaches, window_extremes
from portfolio_manager.alerts.watchlist import watchlist_bands
from portfolio_manager.utils.logs import hide_secrets
from portfolio_manager.utils.single_instance import AlreadyRunning, single_instance

TOKEN = '123456789:AAHfakeTokenForTestsOnly_abcdefghijklmno'


def closes(values: dict[str, float], start: str = '2025-01-02', end: str = '2026-06-30', base: float = 100.0):
    """Business-day closes at base, with the given values on the given days."""
    series = pd.Series(base, index=pd.bdate_range(start, end))
    for day, value in values.items():
        series[pd.Timestamp(day)] = value
    return series


def at(day: str, hour: int = 10, minute: int = 0) -> datetime:
    return datetime.fromisoformat(day).replace(hour=hour, minute=minute)


# THE RULE
def test_the_longest_window_reached_is_reported():
    # lowest close of 12 months 80 (Sep 2025), of 6 months 90 (2 Mar 2026), of 3 months (from 15 Mar) 95 (May 2026)
    series = closes({'2025-09-15': 80.0, '2026-03-02': 90.0, '2026-05-11': 95.0})
    found = breaches('X', series, 85.0, at('2026-06-15'))
    assert found == [Breach('X', AlertKind.LOW, 6, 85.0, at('2026-06-15'), 90.0, date(2026, 3, 2))]
    assert breaches('X', series, 79.0, at('2026-06-15'))[0].window_months == 12
    assert breaches('X', series, 94.0, at('2026-06-15'))[0].window_months == 3
    assert breaches('X', series, 96.0, at('2026-06-15')) == []  # above every low, below every high (100)


def test_a_price_equal_to_the_extreme_counts_and_highs_too():
    series = closes({'2026-05-11': 120.0})
    found = breaches('X', series, 120.0, at('2026-06-15'))
    assert [(b.kind, b.window_months, b.extreme) for b in found] == [(AlertKind.HIGH, 12, 120.0)]


def test_windows_without_closes_are_left_out():
    # the history stops before the 3-month window (e.g. a delisted listing)
    series = closes({}, end='2026-02-27')
    assert set(window_extremes(series, date(2026, 6, 15))) == {12, 6}


def test_windows_longer_than_the_history_are_left_out():
    series = closes({}, start='2026-01-05')  # 5 months of history
    assert set(window_extremes(series, date(2026, 6, 15))) == {3}
    series = closes({'2026-04-15': 90.0}, start='2026-01-05')
    assert breaches('X', series, 85.0, at('2026-06-15'))[0].window_months == 3


def test_the_closes_of_the_day_of_the_price_are_left_out():
    # a close of today stored during the day (lower than the price) does not hide the breach
    series = closes({'2026-06-15': 50.0})
    assert breaches('X', series, 90.0, at('2026-06-15'))[0].window_months == 12


# THE RECORDS
def test_an_alert_is_recorded_once_per_day_and_again_for_a_longer_window(temp_db):
    three = Breach('X', AlertKind.LOW, 3, 94.0, at('2026-06-15'), 95.0, date(2026, 5, 11))
    assert sql.save_price_alert(three, datetime(2026, 6, 15, 10))
    sql.mark_price_alert_sent(three, datetime(2026, 6, 15, 10, 1))
    assert not sql.save_price_alert(three, datetime(2026, 6, 15, 10, 5))  # the same window again: not recorded
    six = Breach('X', AlertKind.LOW, 6, 89.0, at('2026-06-15', 11), 90.0, date(2026, 3, 16))
    assert sql.save_price_alert(six, datetime(2026, 6, 15, 11))  # a longer one: recorded, to be sent
    assert [(b.window_months, sent) for b, sent in sql.query_price_alerts()] == [(6, None)]
    next_day = Breach('X', AlertKind.LOW, 3, 93.0, at('2026-06-16'), 95.0, date(2026, 5, 11))
    assert sql.save_price_alert(next_day, datetime(2026, 6, 16, 10))  # a new day starts afresh


def test_the_monitor_switch_is_kept(temp_db):
    assert not sql.query_alert_monitor_on()
    sql.save_alert_monitor_on(True)
    assert sql.query_alert_monitor_on()
    sql.save_alert_monitor_on(False)
    assert not sql.query_alert_monitor_on()


# THE MONITOR
def test_market_hours_and_next_opening():
    zurich = MARKET_TIME_ZONE
    assert market_open(datetime(2026, 6, 15, 9, 0, tzinfo=zurich))  # Monday
    assert not market_open(datetime(2026, 6, 15, 17, 30, tzinfo=zurich))
    assert not market_open(datetime(2026, 6, 13, 12, 0, tzinfo=zurich))  # Saturday
    friday_evening = datetime(2026, 6, 12, 18, 0, tzinfo=zurich)
    assert next_opening(friday_evening) == datetime(2026, 6, 15, 9, 0, tzinfo=zurich)
    assert next_opening(datetime(2026, 6, 15, 7, 0, tzinfo=zurich)) == datetime(2026, 6, 15, 9, 0, tzinfo=zurich)


class Fakes:
    """Clock, prices, Telegram and keep-awake of a monitor under test."""

    def __init__(self, now: datetime):
        self.now = now.replace(tzinfo=MARKET_TIME_ZONE)
        self.prices: dict = {}
        self.sent: list[str] = []
        self.awake: list[bool] = []
        self.send_error: Exception | None = None
        self.missing: dict[str, pd.Series] = {}  # closes missing from Yahoo's daily bars, by listing
        self.missing_asked: list[str] = []

    def notify(self, text: str):
        if self.send_error is not None:
            raise self.send_error
        self.sent.append(text)

    def keep_awake(self, on: bool) -> bool:
        self.awake.append(on)
        return True

    def monitor(self) -> AlertMonitor:
        return AlertMonitor(
            now=lambda: self.now,
            prices=lambda tickers: self.prices,
            notify=self.notify,
            awake=self.keep_awake,
            missing=self.missing_closes,
        )

    def missing_closes(self, ticker: str, history: pd.DataFrame, start) -> pd.DataFrame:
        self.missing_asked.append(ticker)
        return self.missing.get(ticker, pd.Series(dtype=float)).to_frame('close').reindex(columns=PRICE_COLUMNS)


def store_closes(ticker: str, series: pd.Series, name: str = 'Test fund', currency: str = 'USD'):
    instrument_id = sql.upsert_yahoo_instrument(ticker, {'name_short': name, 'currency': currency})
    sql.save_yahoo_prices(instrument_id, pd.DataFrame({'close': series}))


def test_the_monitor_polls_sends_and_keeps_the_computer_awake_only_when_on_and_open(temp_db):
    store_closes('X', closes({'2026-03-16': 90.0}))
    sql.add_to_watchlist('X', 'USD')
    fakes = Fakes(at('2026-06-15', 10))
    monitor = fakes.monitor()
    fakes.prices = {'X': (89.5, pd.Timestamp('2026-06-15 09:55', tz='Europe/Berlin'))}

    monitor.step()  # off: nothing checked, sleep allowed, the status recorded (running)
    assert fakes.awake == [] and fakes.sent == []
    status = sql.query_alert_monitor_status()
    assert status['seen_at'] == datetime(2026, 6, 15, 10) and not status['keeping_awake']

    sql.save_alert_monitor_on(True)
    monitor.step()
    assert fakes.awake == [True] and sql.query_alert_monitor_status()['keeping_awake']
    assert len(fakes.sent) == 1 and fakes.sent[0].startswith('X (Test fund): 12-month low')
    assert '89.50 USD at 09:55' in fakes.sent[0]
    assert sql.query_alert_monitor_status()['last_poll'] == datetime(2026, 6, 15, 10)

    fakes.prices = {'X': (88.0, pd.Timestamp('2026-06-15 10:01', tz=MARKET_TIME_ZONE))}
    fakes.now += SWITCH_CHECK
    monitor.step()  # a minute later: no poll yet
    assert monitor.status.last_poll == fakes.now - SWITCH_CHECK
    fakes.now += POLL_EVERY
    monitor.step()  # polled again: the same breach is not sent twice
    assert monitor.status.last_poll == fakes.now and len(fakes.sent) == 1

    fakes.now = fakes.now.replace(hour=17, minute=45)  # closed: sleep allowed
    monitor.step()
    assert fakes.awake == [True, False] and not sql.query_alert_monitor_status()['keeping_awake']

    fakes.now = fakes.now.replace(hour=9, minute=5) + timedelta(days=1)
    sql.save_alert_monitor_on(False)  # switched off: sleep allowed
    monitor.step()
    assert fakes.awake == [True, False]


def test_switching_off_during_the_market_hours_lets_the_computer_sleep(temp_db):
    sql.save_alert_monitor_on(True)
    fakes = Fakes(at('2026-06-15', 10))
    monitor = fakes.monitor()
    monitor.step()
    sql.save_alert_monitor_on(False)
    fakes.now += SWITCH_CHECK
    monitor.step()
    assert fakes.awake == [True, False]


def test_run_lets_the_computer_sleep_at_the_end(temp_db, monkeypatch):
    import portfolio_manager.alerts.monitor as monitor_module

    monkeypatch.setattr(monitor_module.clock, 'sleep', lambda seconds: None)
    sql.save_alert_monitor_on(True)
    fakes = Fakes(at('2026-06-15', 10))
    fakes.monitor().run(passes=2)
    assert fakes.awake == [True, False]


def test_only_one_monitor_runs(tmp_path):
    lock = str(tmp_path / 'monitor.lock')
    with single_instance(lock):
        with pytest.raises(AlreadyRunning), single_instance(lock):
            pass
    with single_instance(lock):  # released at the end
        pass


def test_the_monitor_counts_as_running_while_it_records_its_status():
    seen = datetime(2026, 6, 15, 10)
    assert monitor_running({'seen_at': seen}, seen + RUNNING_TIMEOUT)
    assert not monitor_running({'seen_at': seen}, seen + RUNNING_TIMEOUT + timedelta(seconds=1))
    assert not monitor_running(None, seen)


def test_the_logon_task_script():
    script = install_script()
    assert 'tasks.py monitor-alerts' in script and 'pythonw.exe' in script
    assert '-AtLogOn' in script and '-RunLevel Limited' in script and '[TimeSpan]::Zero' in script
    assert '-AllowStartIfOnBatteries' in script and '-MultipleInstances IgnoreNew' in script
    # it wakes the computer on weekdays only, before the opening (the PC's time: Zurich's in the tests)
    assert '-WakeToRun' in script and '-Trigger @($logon, $wake)' in script
    assert '-Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At 08:50' in script
    assert 'Saturday' not in script and 'Sunday' not in script
    assert script.index('Stop-ScheduledTask') < script.index('Register-ScheduledTask')  # restarted with the new code
    assert quoted("C:\\it's") == "'C:\\it''s'"


def test_an_unsent_alert_is_sent_at_the_next_poll(temp_db):
    store_closes('X', closes({}))
    sql.add_to_watchlist('X', 'USD')
    sql.save_alert_monitor_on(True)
    fakes = Fakes(at('2026-06-15', 10))
    monitor = fakes.monitor()
    fakes.prices = {'X': (101.0, pd.Timestamp('2026-06-15 10:00', tz=MARKET_TIME_ZONE))}
    fakes.send_error = telegram.TelegramError('Telegram not reached')
    monitor.step()
    assert fakes.sent == [] and monitor.status.last_error == 'Alerts not sent: Telegram not reached'
    fakes.send_error = None
    fakes.now += SWITCH_CHECK
    monitor.step()  # retried at the next poll only
    assert fakes.sent == []
    fakes.now += POLL_EVERY
    monitor.step()
    assert len(fakes.sent) == 1 and monitor.status.last_error is None
    assert sql.query_price_alerts(unsent_only=True) == []


def test_prices_of_an_earlier_day_are_skipped(temp_db):
    # a US listing in the morning: its latest price is of yesterday's session
    store_closes('X', closes({}))
    sql.add_to_watchlist('X', 'USD')
    sql.save_alert_monitor_on(True)
    fakes = Fakes(at('2026-06-15', 10))
    fakes.prices = {'X': (50.0, pd.Timestamp('2026-06-12 15:59', tz='America/New_York'))}
    monitor = fakes.monitor()
    monitor.step()
    assert fakes.sent == [] and monitor.status.prices == 0


def test_a_listing_with_stale_closes_is_not_checked(temp_db):
    # the stored closes stop in March: the windows would miss three months
    store_closes('X', closes({}, end='2026-03-31'))
    sql.add_to_watchlist('X', 'USD')
    sql.save_alert_monitor_on(True)
    fakes = Fakes(at('2026-06-15', 10))
    fakes.prices = {'X': (50.0, pd.Timestamp('2026-06-15 10:00', tz=MARKET_TIME_ZONE))}
    monitor = fakes.monitor()
    monitor.step()
    assert fakes.sent == [] and monitor.status.stale == ('X (USD)',)


def test_a_failed_download_is_reported_and_the_monitor_goes_on(temp_db):
    sql.add_to_watchlist('X', 'USD')
    sql.save_alert_monitor_on(True)
    fakes = Fakes(at('2026-06-15', 10))
    monitor = fakes.monitor()

    def fail(tickers):
        raise ConnectionError('no network')

    monitor._prices = fail
    monitor.step()
    assert sql.query_alert_monitor_status()['last_error'] == 'Prices not received: no network'


def test_alert_message():
    breach = Breach('IWDA.L', AlertKind.HIGH, 6, 101.234, at('2026-06-15', 14, 5), 100.0, date(2026, 2, 3), 'USD')
    assert alert_message(breach, 'iShares Core MSCI World') == (
        'IWDA.L (iShares Core MSCI World): 6-month high in USD\n'
        '101.23 USD at 14:05 on 15 Jun 2026; highest adjusted close 100.00 USD on 03 Feb 2026'
    )
    in_chf = Breach(
        'IWDA.L', AlertKind.LOW, 3, 88.0, at('2026-06-15', 14, 5), 89.0, date(2026, 5, 4), 'CHF', 100.0, 'USD'
    )
    assert alert_message(in_chf) == (
        'IWDA.L: 3-month low in CHF\n'
        '88.00 CHF (100.00 USD) at 14:05 on 15 Jun 2026; lowest adjusted close 89.00 CHF on 04 May 2026'
    )


# TELEGRAM, WITHOUT THE TOKEN
def test_the_bot_token_is_hidden():
    assert TOKEN not in hide_secrets(f'https://api.telegram.org/bot{TOKEN}/sendMessage')


def test_telegram_errors_do_not_show_the_token(tmp_path, monkeypatch):
    with pytest.raises(telegram.TelegramError, match='missing'):
        telegram.send_message('hi', folder=str(tmp_path))
    (tmp_path / telegram.TELEGRAM_FILE).write_text(f'{{"bot_token": "{TOKEN}", "chat_id": "42"}}')

    def unreachable(url, **kwargs):
        raise requests.ConnectionError(f'Max retries exceeded with url: {url}')

    monkeypatch.setattr(telegram.requests, 'post', unreachable)
    with pytest.raises(telegram.TelegramError) as error:
        telegram.send_message('hi', folder=str(tmp_path))
    assert TOKEN not in str(error.value) and 'Telegram not reached' in str(error.value)


# THE ALERTS PAGE
def test_watchlist_bands(temp_db):
    store_closes('X', closes({'2026-05-11': 95.0, '2026-06-12': 99.0}))
    store_closes('Y', closes({}, start='2026-02-02'))
    sql.add_to_watchlist('X', 'USD')
    sql.add_to_watchlist('Y', 'USD')
    bands = watchlist_bands(date(2026, 6, 15)).set_index('ticker')
    assert bands.loc['X', 'last_close'] == 99.0 and bands.loc['X', 'last_day'] == date(2026, 6, 12)
    assert bands.loc['X', 'low_3m'] == 95.0 and bands.loc['X', 'high_12m'] == 100.0
    assert bands.loc['Y', 'low_3m'] == 100.0 and pd.isna(bands.loc['Y', 'low_6m'])


def test_the_alerts_page_is_drawn(temp_db):
    from portfolio_manager.dashboard.alerts_page import build_content_alerts

    store_closes('X', closes({}))
    sql.add_to_watchlist('X', 'USD')
    sql.save_price_alert(
        Breach('X', AlertKind.LOW, 3, 94.0, at('2026-06-15'), 95.0, date(2026, 5, 11)), datetime(2026, 6, 15, 10)
    )
    text = str(build_content_alerts())
    assert 'Test fund' in text and '3-month low' in text and 'not yet' in text


def test_the_setup_instructions_are_open_until_the_bot_is_configured(tmp_path, monkeypatch):
    import portfolio_manager.dashboard.alerts_page as page

    monkeypatch.setattr(page, 'telegram_configured', lambda: False)
    assert page.setup_instructions().open
    monkeypatch.setattr(page, 'telegram_configured', lambda: True)
    assert not page.setup_instructions().open
    assert not telegram.telegram_configured(folder=str(tmp_path))
    (tmp_path / telegram.TELEGRAM_FILE).write_text('{}')
    assert telegram.telegram_configured(folder=str(tmp_path))


def test_the_monitor_label_and_status(temp_db):
    from portfolio_manager.dashboard.alerts_page import build_content_alerts, monitor_label, status_text

    assert monitor_label(False) == 'Monitor status: disabled' and monitor_label(True) == 'Monitor status: enabled'
    assert status_text() == []  # disabled: no status lines
    assert 'Monitor status: disabled' in str(build_content_alerts())
    sql.save_alert_monitor_on(True)
    assert 'The monitor is not running' in str(status_text()[0])  # it never recorded its status
    now = datetime.now(MARKET_TIME_ZONE).replace(tzinfo=None)
    status = {'keeping_awake': False, 'last_poll': None, 'prices': 0, 'stale': 'X,Y', 'last_error': None}
    sql.save_alert_monitor_status({**status, 'seen_at': now})
    lines = [str(line) for line in status_text()]
    assert 'Markets' in lines[0] and 'X, Y' in lines[-1]
    sql.save_alert_monitor_status({**status, 'seen_at': now - RUNNING_TIMEOUT - timedelta(minutes=1)})
    assert 'The monitor is not running' in str(status_text()[0])
    assert 'Monitor status: enabled' in str(build_content_alerts())


class FakeAdapter:
    # two accounts' instruments: by id, with the listings found
    details = {
        'Portfolio CHF': pd.DataFrame(
            {'symbol': ['IWDC', 'MINT', None], 'name': ['World', 'Short dollar', 'Bond 2049'],
             'isin': ['IE1', 'IE2', 'IT9']}, index=[1, 2, 3],
        ),
        'Portfolio EUR': pd.DataFrame(
            {'symbol': ['IWDC', 'BTP'], 'name': ['World', 'Bond 2049'], 'isin': ['IE1', 'IT9']}, index=[7, 8]
        ),
    }  # fmt: skip
    listings = {'Portfolio CHF': {1: 'IWDC.SW', 2: 'MINT.L'}, 'Portfolio EUR': {7: 'IWDC.SW'}}

    def instruments(self, account):
        return self.details[account.name]

    def yahoo_listings(self, account):
        return self.listings[account.name]


@pytest.fixture
def portfolios(temp_db, monkeypatch):
    import portfolio_manager.alerts.watchlist as watchlist
    from portfolio_manager.config.accounts import Brokers, add_account

    add_account('Portfolio CHF', Brokers.DEGIRO, currency='CHF')
    add_account('Portfolio EUR', Brokers.DEGIRO, currency='EUR')
    add_account('Not connected', Brokers.DEGIRO)
    monkeypatch.setattr(watchlist, 'broker_adapter', lambda account: FakeAdapter())
    held = {'Portfolio CHF': {1, 3}, 'Portfolio EUR': {8}}
    monkeypatch.setattr(watchlist, 'held_instruments', lambda account: held[account.name])


def test_the_instruments_of_the_portfolios(portfolios):
    from portfolio_manager.alerts.watchlist import portfolio_instruments

    table = portfolio_instruments()
    rows = {r['symbol']: (r['ticker'], r['held_in'], r['formerly_in'], r['currencies']) for _, r in table.iterrows()}
    assert rows == {
        'IWDC': ('IWDC.SW', ['Portfolio CHF'], ['Portfolio EUR'], ['CHF']),  # one row per listing, alerts where held
        'IT9': ('', ['Portfolio CHF', 'Portfolio EUR'], [], ['CHF', 'EUR']),  # no listing: one row per ISIN
        'MINT': ('MINT.L', [], ['Portfolio CHF'], ['CHF']),  # held before: alerts in that account's currency
    }
    assert table['held_in'].map(bool).tolist() == [True, True, False]  # the held ones first


def test_the_portfolio_instruments_on_the_alerts_page(portfolios):
    from portfolio_manager.dashboard.alerts_page import portfolio_entries, portfolio_table

    sql.add_to_watchlist('IWDC.SW', 'CHF')
    text = str(portfolio_table())
    assert 'no Yahoo listing' in text and 'in the watchlist' in text and "'ticker': 'MINT.L'" in text
    assert 'Add all held (0)' in text and 'Add all (1)' in text
    assert portfolio_entries(held_only=True) == [] and portfolio_entries(held_only=False) == [('MINT.L', 'CHF')]


def click(client, button) -> dict:
    # a button of the watchlist callback, as the browser sends the click (pattern-matching buttons: none drawn)
    deps = client.get('/_dash-dependencies').get_json()
    dep = next(d for d in deps if 'alerts-portfolio' in d['output'])
    outputs = [o.rsplit('.', 1) for o in dep['output'].strip('.').split('...')]
    inputs = [dict(i, value=[] if isinstance(i['id'], dict) else (1 if i['id'] == button else None))
              for i in dep['inputs']]  # fmt: skip
    payload = {
        'output': dep['output'],
        'outputs': [{'id': i, 'property': p} for i, p in outputs],
        'inputs': inputs,
        'state': [dict(s, value=None) for s in dep.get('state', [])],
        'changedPropIds': [f'{button}.n_clicks'],
    }
    response = client.post('/_dash-update-component', data=json.dumps(payload), content_type='application/json')
    assert response.status_code == 200, response.data[:1000]
    return response.get_json()['response']


def test_add_all_held_adds_the_held_listings(portfolios, monkeypatch):
    import portfolio_manager.dashboard.alerts_page as page
    from portfolio_manager.dashboard.app import app

    monkeypatch.setattr(page, 'watch_listing', lambda ticker, currency: sql.add_to_watchlist(ticker, currency))
    response = click(app.server.test_client(), 'alerts-watch-held')
    text = json.dumps(response)
    assert sql.query_watchlist() == [('IWDC.SW', 'CHF')]
    assert 'IWDC.SW (CHF) added' in text and 'in the watchlist' in text


# ALERTS IN THE BASE CURRENCY OF A PORTFOLIO
def store_usd_listing_and_rate():
    # X in USD: 95 on 11 May, 100 otherwise; USDCHF=X: 0.90, 0.80 from June (the dollar falls)
    store_closes('X', closes({'2026-05-11': 95.0}))
    rate = closes({}, base=0.9)
    rate[rate.index >= pd.Timestamp('2026-06-01')] = 0.8
    store_closes('USDCHF=X', rate, name='USD/CHF', currency='CHF')


def test_the_alerts_of_a_listing_in_another_currency(temp_db):
    store_usd_listing_and_rate()
    sql.add_to_watchlist('X', 'USD')
    sql.add_to_watchlist('X', 'CHF')
    sql.save_alert_monitor_on(True)
    fakes = Fakes(at('2026-06-15', 10))
    now = pd.Timestamp('2026-06-15 10:00', tz=MARKET_TIME_ZONE)
    fakes.prices = {'X': (99.0, now), 'USDCHF=X': (0.80, now)}
    fakes.monitor().step()
    # in USD 99 is above the low of 95; in CHF 79.20 is below every close (80 since June, 85.50 at the lowest before)
    assert fakes.sent == [
        'X (Test fund): 12-month low in CHF\n'
        '79.20 CHF (99.00 USD) at 10:00 on 15 Jun 2026; lowest adjusted close 80.00 CHF on 01 Jun 2026'
    ]


def test_the_bands_in_the_currency_of_the_alerts(temp_db):
    store_usd_listing_and_rate()
    store_closes('P', closes({}, base=1000.0), currency='GBp')  # pence
    for ticker, currency in [('X', 'USD'), ('X', 'CHF'), ('P', 'GBP')]:
        sql.add_to_watchlist(ticker, currency)
    bands = watchlist_bands(date(2026, 6, 15)).set_index(['ticker', 'currency'])
    assert bands.loc[('X', 'USD'), 'low_3m'] == 95.0 and bands.loc[('X', 'CHF'), 'low_3m'] == pytest.approx(80.0)
    assert bands.loc[('X', 'CHF'), 'high_3m'] == pytest.approx(90.0)
    assert bands.loc[('P', 'GBP'), 'last_close'] == pytest.approx(10.0)
    assert bands.loc[('P', 'GBP'), 'listing_currency'] == 'GBp'


def test_watch_listing_downloads_the_exchange_rate(temp_db, monkeypatch):
    import portfolio_manager.alerts.watchlist as watchlist

    store_closes('X', closes({}))
    downloaded = []
    monkeypatch.setattr(watchlist, 'refresh_history', lambda ticker: downloaded.append(ticker) or 'updated')
    assert watchlist.watch_listing('x', 'CHF') is None and watchlist.watch_listing('X') is None
    assert downloaded == ['X', 'USDCHF=X', 'X'] and sql.query_watchlist() == [('X', 'CHF'), ('X', 'USD')]


def test_the_upgrade_keeps_the_watchlist_and_alerts_in_their_listing_currency(temp_db):
    from sqlalchemy import text

    from portfolio_manager.storage.migrations import UPGRADE_STEPS

    store_closes('X', closes({}), currency='GBp')
    with temp_db.begin() as connection:
        connection.execute(text('DROP TABLE watchlist'))
        connection.execute(text('CREATE TABLE watchlist (ticker VARCHAR PRIMARY KEY, added_at DATETIME NOT NULL)'))
        connection.execute(text("INSERT INTO watchlist VALUES ('X', '2026-06-01 10:00:00')"))
        connection.execute(text('DROP TABLE price_alerts'))
        connection.execute(text(
            'CREATE TABLE price_alerts (ticker VARCHAR, day DATE, kind VARCHAR, window_months INTEGER, price FLOAT, '
            'price_at DATETIME, extreme FLOAT, extreme_day DATE, detected_at DATETIME, sent_at DATETIME, '
            'PRIMARY KEY (ticker, day, kind))'
        ))  # fmt: skip
        connection.execute(text(
            "INSERT INTO price_alerts VALUES ('X', '2026-06-15', 'low', 3, 94.0, '2026-06-15 10:00:00', 95.0, "
            "'2026-05-11', '2026-06-15 10:00:05', NULL)"
        ))  # fmt: skip
        UPGRADE_STEPS[10](connection)
    assert sql.query_watchlist() == [('X', 'GBP')]
    [(breach, sent)] = sql.query_price_alerts()
    assert (breach.ticker, breach.currency, breach.window_months, sent) == ('X', 'GBP', 3, None)


def test_live_prices_in_the_currency_yahoo_reports(temp_db):
    # VDET.SW: labelled CHF by Yahoo, daily closes in USD (currency fix), live prices from its CHF line
    store_closes('VDET.SW', closes({'2026-06-12': 41.21}, base=42.0), name='EM bonds', currency='CHF')
    sql.save_currency_fix('VDET.SW', 'CHF', 'USD', 0.0, 1)
    store_closes('USDCHF=X', closes({}, base=0.8646), name='USD/CHF', currency='CHF')
    store_closes('CHFUSD=X', closes({}, base=1 / 0.8646), name='CHF/USD', currency='USD')
    for currency in ('USD', 'CHF'):
        sql.add_to_watchlist('VDET.SW', currency)
    sql.save_alert_monitor_on(True)
    fakes = Fakes(at('2026-06-15', 10))
    now = pd.Timestamp('2026-06-15 09:00', tz=MARKET_TIME_ZONE)
    fakes.prices = {'VDET.SW': (35.877, now)}  # 41.50 USD: above the lows, in either currency
    monitor = fakes.monitor()
    monitor.step()
    assert fakes.sent == [] and monitor.status.stale == ()
    fakes.prices = {'VDET.SW': (35.0, now)}  # 40.48 USD, 35.00 CHF: below the lowest closes
    fakes.now += POLL_EVERY
    monitor.step()
    assert sorted(fakes.sent) == [
        'VDET.SW (EM bonds): 12-month low in CHF\n'
        '35.00 CHF at 09:00 on 15 Jun 2026; lowest adjusted close 35.63 CHF on 12 Jun 2026',
        'VDET.SW (EM bonds): 12-month low in USD\n'
        '40.48 USD (35.00 CHF) at 09:00 on 15 Jun 2026; lowest adjusted close 41.21 USD on 12 Jun 2026',
    ]


def test_an_entry_needs_the_rates_of_its_closes_and_of_its_live_prices(temp_db):
    from portfolio_manager.alerts.currency import needed_pairs, watchlist_listings

    store_closes('VDET.SW', closes({}), currency='CHF')
    sql.save_currency_fix('VDET.SW', 'CHF', 'USD', 0.0, 1)
    assert needed_pairs('VDET.SW', 'USD') == ['CHFUSD=X'] and needed_pairs('VDET.SW', 'CHF') == ['USDCHF=X']
    sql.add_to_watchlist('VDET.SW', 'EUR')
    assert watchlist_listings() == ['VDET.SW', 'USDEUR=X', 'CHFEUR=X']


def drawn_ids(component) -> list[dict]:
    # the ids of the pattern-matching components drawn in a part of the page
    ids = [component.id] if isinstance(getattr(component, 'id', None), dict) else []
    children = getattr(component, 'children', None)
    for child in children if isinstance(children, list) else [children]:
        if hasattr(child, 'to_plotly_json'):
            ids += drawn_ids(child)
    return ids


def pattern(spec: dict) -> dict | None:
    # the id of a callback input as /_dash-dependencies gives it: a pattern is a JSON text
    raw = spec['id']
    return json.loads(raw) if isinstance(raw, str) and raw.startswith('{') else None


def click_row(client, button_id: dict) -> dict:
    # a button drawn in a row, as the browser sends its click: the callback's pattern input with the same keys gets it
    deps = client.get('/_dash-dependencies').get_json()
    dep = next(d for d in deps if 'alerts-portfolio' in d['output'])
    outputs = [o.rsplit('.', 1) for o in dep['output'].strip('.').split('...')]

    def entry(spec):  # a pattern input: the list of the matching buttons, with their clicks
        ids = pattern(spec)
        if ids is None:
            return dict(spec, value=None)
        same = set(ids) == set(button_id) and ids['type'] == button_id['type']
        return [{'id': button_id, 'property': spec['property'], 'value': 1}] if same else []

    payload = {
        'output': dep['output'],
        'outputs': [{'id': i, 'property': p} for i, p in outputs],
        'inputs': [entry(i) for i in dep['inputs']],
        'state': [dict(s, value=None) for s in dep.get('state', [])],
        'changedPropIds': [json.dumps(button_id, sort_keys=True, separators=(',', ':')) + '.n_clicks'],
    }
    response = client.post('/_dash-update-component', data=json.dumps(payload), content_type='application/json')
    assert response.status_code == 200, response.data[:1000]
    return response.get_json()['response']


def test_the_row_buttons_reach_the_callback(portfolios, monkeypatch):
    import portfolio_manager.dashboard.alerts_page as page
    from portfolio_manager.dashboard.app import app

    monkeypatch.setattr(page, 'watchlist_bands', lambda day: pd.DataFrame(
        [{'ticker': 'EMLI.SW', 'currency': 'USD', 'name': 'EM', 'listing_currency': 'USD', 'last_close': 62.4,
          'last_day': date(2026, 6, 12)}]
    ).reindex(columns=watchlist_bands(date(2026, 6, 15)).columns))  # fmt: skip
    sql.add_to_watchlist('EMLI.SW', 'USD')
    buttons = drawn_ids(page.watchlist_table()) + drawn_ids(page.portfolio_table())
    assert {b['type'] for b in buttons} == {'alerts-remove', 'alerts-watch'}
    # each drawn button has the keys of one of the callback's pattern inputs (otherwise its clicks are lost)
    deps = app.server.test_client().get('/_dash-dependencies').get_json()
    dep = next(d for d in deps if 'alerts-portfolio' in d['output'])
    patterns = [pattern(i) for i in dep['inputs'] if pattern(i) is not None]
    for button in buttons:
        assert any(set(p) == set(button) and p['type'] == button['type'] for p in patterns), button
    remove = next(b for b in buttons if b['type'] == 'alerts-remove')
    text = json.dumps(click_row(app.server.test_client(), remove))
    assert sql.query_watchlist() == [] and 'EMLI.SW (USD) removed' in text
    monkeypatch.setattr(page, 'watch_listing', lambda ticker, currency: sql.add_to_watchlist(ticker, currency))
    add = next(b for b in buttons if b['type'] == 'alerts-watch')
    text = json.dumps(click_row(app.server.test_client(), add))
    assert sql.query_watchlist() == [(add['ticker'], add['currencies'])] and 'added' in text


# THE SEARCH OF THE WATCHLIST
def test_the_search_shows_the_exchange_and_the_currency_of_the_prices(temp_db):
    from portfolio_manager.dashboard.alerts_page import search_options

    sql.upsert_yahoo_instrument('VDET.SW', {'name_long': 'EM bonds', 'currency': 'CHF', 'exchange': 'EBS'})
    sql.save_currency_fix('VDET.SW', 'CHF', 'USD', 0.0, 1)  # the closes are in USD
    sql.upsert_yahoo_instrument('VDET.L', {'name_long': 'EM bonds', 'currency': 'USD', 'exchange': 'XYZ'})
    options = search_options('vdet')
    assert [o['label'] for o in options] == ['VDET.L: EM bonds (XYZ, USD)', 'VDET.SW: EM bonds (SIX, USD)']
    assert all('vdet' in o['search'] for o in options)  # the dropdown keeps the options matching the typed text


def test_a_ticker_not_stored_can_be_looked_up_on_yahoo(temp_db):
    from portfolio_manager.dashboard.alerts_page import search_options

    sql.upsert_yahoo_instrument('VWRL.SW', {'name_long': 'All-World', 'currency': 'CHF', 'exchange': 'EBS'})
    assert [o['value'] for o in search_options('VWRL')] == ['VWRL.SW']  # VWRL alone is not a Yahoo ticker
    assert search_options('vwrl.l') == [
        {'label': 'VWRL.L: look it up on Yahoo Finance', 'value': 'VWRL.L', 'search': 'vwrl.l'}
    ]
    assert search_options('all world fund') == []  # neither a stored name nor a ticker


def test_add_without_a_pick_asks_for_one(temp_db):
    from portfolio_manager.dashboard.app import app

    text = json.dumps(click(app.server.test_client(), 'alerts-add'))
    assert 'Search for an instrument first' in text and sql.query_watchlist() == []


def test_the_computer_is_kept_awake_from_before_the_opening_but_checked_from_the_opening(temp_db):
    from portfolio_manager.alerts.monitor import WAKE_BEFORE, awake_hours

    store_closes('X', closes({'2026-03-16': 90.0}))
    sql.add_to_watchlist('X', 'USD')
    sql.save_alert_monitor_on(True)
    fakes = Fakes(at('2026-06-15', 8) + timedelta(minutes=55))  # a Monday, 08:55: woken by the task at 08:50
    monitor = fakes.monitor()
    fakes.prices = {'X': (89.5, pd.Timestamp('2026-06-15 08:55', tz=MARKET_TIME_ZONE))}
    monitor.step()
    assert fakes.awake == [True] and monitor.status.last_poll is None and fakes.sent == []  # awake, no check yet
    fakes.now = at('2026-06-15', 9)
    monitor.step()
    assert monitor.status.last_poll == fakes.now and len(fakes.sent) == 1
    assert WAKE_BEFORE == timedelta(minutes=10)
    assert not awake_hours(datetime(2026, 6, 15, 8, 49)) and awake_hours(datetime(2026, 6, 15, 8, 50))
    assert not awake_hours(datetime(2026, 6, 13, 10))  # a Saturday
    sql.save_alert_monitor_on(False)
    fakes.now = at('2026-06-16', 8) + timedelta(minutes=55)
    monitor.step()  # switched off: the computer may sleep again after the wake
    assert fakes.awake == [True, False]


def test_a_breach_is_checked_again_with_the_closes_missing_from_yahoo(temp_db):
    # CHDIV.SW on 30 Dec 2026: above the highest stored close, not above the close of 29 Dec, missing from Yahoo's
    # daily bars
    gap = pd.Timestamp('2026-06-12')  # a trading day missing from the stored closes
    store_closes('H', closes({'2026-03-16': 105.0}).drop(index=gap))
    store_closes('L', closes({'2026-03-16': 105.0}).drop(index=gap))
    sql.add_to_watchlist('H', 'USD')
    sql.add_to_watchlist('L', 'USD')
    sql.save_alert_monitor_on(True)
    fakes = Fakes(at('2026-06-15', 10))
    monitor = fakes.monitor()
    fakes.missing = {'H': pd.Series({gap: 107.0}), 'L': pd.Series({gap: 101.0})}
    time = pd.Timestamp('2026-06-15 09:55', tz=MARKET_TIME_ZONE)
    fakes.prices = {'H': (106.0, time), 'L': (106.0, time)}
    monitor.step()
    assert [b.ticker for b, _ in sql.query_price_alerts()] == ['L']  # H: 107 on the missing day, not a high
    assert sorted(fakes.missing_asked) == ['H', 'L']
    fakes.now += POLL_EVERY
    monitor.step()  # the closes looked up are reused for a while
    assert sorted(fakes.missing_asked) == ['H', 'L']
    fakes.now += GAPS_KEPT
    monitor.step()  # then looked up again (Yahoo may have published a close meanwhile)
    assert sorted(fakes.missing_asked) == ['H', 'H', 'L', 'L']
    fakes.prices = {'H': (99.0, time), 'L': (99.0, time)}
    fakes.now = at('2026-06-16', 10).replace(tzinfo=MARKET_TIME_ZONE)
    monitor.step()  # no breach: no lookup
    assert len(fakes.missing_asked) == 4


def test_the_missing_closes_are_the_official_ones_first_then_the_last_hourly_prices(monkeypatch):
    # stored: up to 28 Dec, 18 Dec without a close; Yahoo's daily bars: the 29 Dec close published since (and a
    # distribution), 18 Dec never; its hourly bars: both
    days = pd.bdate_range('2026-12-14', '2026-12-28')
    stored = pd.DataFrame({'close': 10.0, 'dividend': float('nan'), 'capital_gain': float('nan')}, index=days)
    stored.loc['2026-12-18', 'close'] = float('nan')
    official = pd.DataFrame(
        {'close': [10.0, float('nan'), 12.5], 'dividend': [float('nan'), float('nan'), 0.3]},
        index=pd.DatetimeIndex(['2026-12-17', '2026-12-18', '2026-12-29']),
    )
    hourly = pd.DataFrame({'close': [11.0, 12.9]}, index=pd.DatetimeIndex(['2026-12-18', '2026-12-29']))
    asked = []

    def hourly_missing(ticker, daily, start):
        asked.append(daily.index.max())  # the official closes are known before the hourly bars are looked at
        return hourly[~hourly.index.isin(daily['close'].dropna().index)]

    monkeypatch.setattr(monitor_module, 'download_history', lambda ticker, start: official)
    monkeypatch.setattr(monitor_module, 'missing_days', hourly_missing)
    found = missing_closes('X', stored, days[0].date())
    assert found['close'].to_dict() == {pd.Timestamp('2026-12-18'): 11.0, pd.Timestamp('2026-12-29'): 12.5}  # not 12.9
    assert found.loc['2026-12-29', 'dividend'] == 0.3 and pd.isna(found.loc['2026-12-18', 'dividend'])
    assert asked == [pd.Timestamp('2026-12-29')]


def test_lows_and_highs_are_those_of_the_closes_adjusted_for_distributions(temp_db):
    # V3GH.SW on 30 Dec 2026: its lowest close (20 Nov) came before a distribution: adjusted, the price is above it
    series = closes({'2026-03-16': 101.0, '2026-05-15': 98.0}, end='2026-06-12')
    dividends = pd.Series(float('nan'), index=series.index)
    dividends[pd.Timestamp('2026-06-01')] = 3.0  # ex-date: the closes before it scaled by 1 - 3 / 100
    series[series.index >= pd.Timestamp('2026-06-01')] = 97.9
    for ticker in ('D', 'R'):
        instrument_id = sql.upsert_yahoo_instrument(ticker, {'name_short': 'Bond fund', 'currency': 'USD'})
        sql.save_yahoo_prices(
            instrument_id, pd.DataFrame({'close': series, 'dividend': dividends if ticker == 'D' else None})
        )
        sql.add_to_watchlist(ticker, 'USD')
    sql.save_alert_monitor_on(True)
    fakes = Fakes(at('2026-06-15', 10))
    time = pd.Timestamp('2026-06-15 09:55', tz=MARKET_TIME_ZONE)
    fakes.prices = {'D': (97.5, time), 'R': (97.5, time)}
    fakes.monitor().step()
    alerts = {b.ticker: b for b, _ in sql.query_price_alerts()}
    assert set(alerts) == {'R'}  # D: 98 x 0.97 = 95.06 before the distribution, not a low
    assert alerts['R'].extreme == 97.9
    bands = watchlist_bands(date(2026, 6, 15)).set_index('ticker')
    assert bands.loc['D', 'last_close'] == 97.9  # the actual last close
    assert bands.loc['D', 'low_3m'] == pytest.approx(98.0 * 0.97)
    assert bands.loc['D', 'high_6m'] == pytest.approx(101.0 * 0.97)
    assert bands.loc['R', 'low_3m'] == 97.9
    assert 'lowest adjusted close 97.90 USD' in alert_message(alerts['R'])
