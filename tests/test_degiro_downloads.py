"""The Degiro records downloaded from shortly before the last successful download, over ten years once a week."""

import threading
from datetime import date, datetime, timedelta

import pandas as pd
import pytest
from degiro_connector.quotecast.models.chart import Interval

import portfolio_manager.analytics.price_updates as price_updates
import portfolio_manager.brokers.degiro.adapter as adapter
import portfolio_manager.brokers.degiro.charts as charts
import portfolio_manager.brokers.degiro.transactions as transactions
import portfolio_manager.storage.models as tables
import portfolio_manager.storage.queries as sql
from portfolio_manager.config.accounts import Brokers, add_account
from portfolio_manager.utils.locks import ACCOUNT_UPDATES


@pytest.fixture
def downloads(temp_db, monkeypatch):
    # the Degiro downloads of an update faked: the first day each one is asked for
    asked = {}
    monkeypatch.setattr(adapter, 'get_degiro_connection', lambda account: object())
    monkeypatch.setattr(adapter, 'connect_account', lambda account, conn: account)
    monkeypatch.setattr(adapter, 'fetch_portfolio_products_info', lambda account, degiro_conn: None)
    for name in ('fetch_tx_history', 'fetch_account_movements', 'fetch_portfolio_charts', 'fetch_fx_charts'):
        monkeypatch.setattr(
            adapter, name, lambda account, degiro_conn, since, name=name: asked.__setitem__(name, since)
        )
    return asked


def test_an_update_downloads_from_seven_days_before_the_last_successful_download(downloads):
    account = add_account('Portfolio CHF', Brokers.DEGIRO, currency='CHF')
    # the first time: the full ten years
    adapter.DegiroAdapter().update(account)
    assert set(downloads.values()) == {None}
    first = sql.query_degiro_download('Portfolio CHF')
    assert first.full_at == first.last_at
    # then from seven days before the last download, every record and chart
    adapter.DegiroAdapter().update(account)
    assert set(downloads.values()) == {first.last_at.date() - timedelta(days=7)}
    second = sql.query_degiro_download('Portfolio CHF')
    assert second.last_at >= first.last_at and second.full_at == first.full_at  # not a full download
    # a full download asked for: the ten years again
    adapter.DegiroAdapter().update(account, full=True)
    assert set(downloads.values()) == {None}
    assert sql.query_degiro_download('Portfolio CHF').full_at > first.full_at


def test_a_failed_download_is_not_saved(downloads, monkeypatch):
    account = add_account('Portfolio CHF', Brokers.DEGIRO, currency='CHF')

    def failing(account, degiro_conn, since):
        raise ConnectionError('Degiro unavailable')

    monkeypatch.setattr(adapter, 'fetch_fx_charts', failing)
    with pytest.raises(ConnectionError):
        adapter.DegiroAdapter().update(account)
    assert sql.query_degiro_download('Portfolio CHF') is None  # the next update downloads the ten years


def test_the_shortest_chart_period_covering_the_days_since():
    today = date.today()
    assert charts.chart_period(today - timedelta(days=8)) == Interval.P1M
    assert charts.chart_period(today - timedelta(days=5)) == Interval.P1W
    assert charts.chart_period(today - timedelta(days=60)) == Interval.P3M
    assert charts.chart_period(today - timedelta(days=4000)) == Interval.P10Y


def test_the_charts_stored_are_downloaded_over_the_recent_period_the_others_over_ten_years(temp_db, monkeypatch):
    product_info_df = pd.DataFrame(
        {'id': [1, 2], 'vwd_id': [101, 102], 'vwd_identifier_type': 'issueid', 'name': 'x'}, index=[1, 2]
    )
    sql.insert_degiro_hist(1, pd.DataFrame({'price': [1.0]}, index=pd.DatetimeIndex(['2026-12-29'])))
    periods = {}

    class Fetcher:
        def __init__(self, user_token):
            pass

    def fetch(chart_fetcher, vwd_id, period):
        periods[vwd_id] = period
        return pd.DataFrame()

    class Conn:
        def get_client_details(self):
            return {'data': {'id': 1}}

    monkeypatch.setattr(charts, 'ChartFetcher', Fetcher)
    monkeypatch.setattr(charts, 'fetch_hist_data_single', fetch)
    charts.fetch_charts(degiro_conn=Conn(), product_info_df=product_info_df, since=date.today() - timedelta(days=8))
    assert periods == {101: Interval.P1M, 102: Interval.P10Y}  # 2 has no stored history
    charts.fetch_charts(degiro_conn=Conn(), product_info_df=product_info_df)
    assert periods == {101: Interval.P10Y, 102: Interval.P10Y}


def test_an_update_takes_the_chart_ids_from_the_stored_product_details(temp_db, monkeypatch):
    products = pd.DataFrame(
        {'id': [1, 2], 'vwd_id': [101, 102], 'vwd_identifier_type': 'issueid', 'name': ['a', 'b']}, index=[1, 2]
    )
    asked, fetched = [], []

    class Fetcher:
        def __init__(self, user_token):
            pass

    class Conn:
        def get_client_details(self):
            return {'data': {'id': 1}}

    monkeypatch.setattr(charts, 'ChartFetcher', Fetcher)
    monkeypatch.setattr(
        charts, 'fetch_hist_data_single', lambda chart_fetcher, vwd_id, period: fetched.append(vwd_id) or pd.DataFrame()
    )
    monkeypatch.setattr(
        charts, 'fetch_product_info', lambda degiro_conn, product_ids: asked.append(product_ids) or products
    )
    monkeypatch.setattr(charts, 'query_products', lambda product_id: products[products['id'].isin(product_id)])
    week_ago = date.today() - timedelta(days=7)
    charts.fetch_charts(degiro_conn=Conn(), product_ids=[1, 2], since=week_ago)  # an update: the stored details
    assert asked == [] and sorted(fetched) == [101, 102]
    charts.fetch_charts(degiro_conn=Conn(), product_ids=[1, 2, 3], since=week_ago)  # 3 not stored: Degiro asked
    charts.fetch_charts(degiro_conn=Conn(), product_ids=[1, 2])  # the full download: Degiro asked
    assert asked == [[1, 2, 3], [1, 2]]


def test_the_records_since_a_day_are_added_to_the_stored_ones(temp_db, monkeypatch):
    account = add_account('Portfolio CHF', Brokers.DEGIRO, currency='CHF')
    old = pd.DataFrame(
        {'id': [1], 'change': [100.0]}, index=pd.DatetimeIndex([pd.Timestamp('2025-03-03')], name='date')
    )
    sql.upsert_degiro_records(tables.DegiroCashMovement, 'Portfolio CHF', old)

    class Overview:
        def __init__(self, movements):
            self.cash_movements = movements

    class Conn:
        def __init__(self, movements):
            self.movements, self.asked = movements, []

        def get_account_overview(self, overview_request, raw):
            self.asked.append(overview_request.from_date)
            return Overview(self.movements)

    monkeypatch.setattr(transactions.fu, 'save_stored_to_excel', lambda read, file_name, folder_name: None)
    since = date.today() - timedelta(days=8)
    conn = Conn([[('date', pd.Timestamp(date.today()).isoformat()), ('id', 2), ('change', 5.0)]])
    transactions.fetch_account_movements(account, degiro_conn=conn, since=since)
    assert conn.asked == [since]
    assert sql.query_degiro_records(tables.DegiroCashMovement, 'Portfolio CHF')['id'].tolist() == [1, 2]
    # none since that day: the stored ones kept
    transactions.fetch_account_movements(account, degiro_conn=Conn([]), since=since)
    assert sql.query_degiro_records(tables.DegiroCashMovement, 'Portfolio CHF')['id'].tolist() == [1, 2]
    # without a day: the last ten years
    conn = Conn([])
    transactions.fetch_account_movements(account, degiro_conn=conn)
    assert conn.asked == [date(date.today().year - 10, 1, 1)]


def test_the_full_download_runs_in_the_background_once_a_week(temp_db, monkeypatch):
    add_account('Portfolio CHF', Brokers.DEGIRO, currency='CHF')
    add_account('Portfolio EUR', Brokers.DEGIRO, currency='EUR')
    add_account('Not connected', Brokers.DEGIRO)  # no currency yet: never downloaded in the background
    downloaded = []
    fail = set()

    def update(self, account, full=False):
        if account.name in fail:
            raise ConnectionError('Degiro unavailable')
        downloaded.append((account.name, full))
        sql.save_degiro_download(account.name, at=now, full=True)
        return account

    monkeypatch.setattr(adapter.DegiroAdapter, 'update', update)
    now = datetime(2026, 12, 30, 20, 0)
    sql.save_degiro_download('Portfolio EUR', at=now - timedelta(days=2), full=True)  # a full download 2 days ago
    updater = price_updates.BackgroundUpdater()
    assert updater.full_degiro_downloads(now) == ['Portfolio CHF']
    assert downloaded == [('Portfolio CHF', True)]  # over ten years
    # a week later: both again
    downloaded.clear()
    now += timedelta(days=7)
    assert updater.full_degiro_downloads(now) == ['Portfolio CHF', 'Portfolio EUR']
    # not while an account updates (the next pass)
    now += timedelta(days=7)
    with ACCOUNT_UPDATES:
        assert updater.full_degiro_downloads(now) == []
    # a failed download is tried again after RETRY_AFTER, not at the next pass
    fail.add('Portfolio CHF')
    assert updater.full_degiro_downloads(now) == ['Portfolio EUR']
    fail.clear()
    assert updater.full_degiro_downloads(now + timedelta(minutes=15)) == []
    assert updater.full_degiro_downloads(now + price_updates.RETRY_AFTER) == ['Portfolio CHF']


def test_an_update_waits_for_the_download_in_the_background(temp_db, monkeypatch):
    import portfolio_manager.dashboard.data_service as service

    account = add_account('Portfolio CHF', Brokers.DEGIRO, currency='CHF')
    order = []
    monkeypatch.setattr(service, 'refresh_account', lambda account: order.append('update'))
    ACCOUNT_UPDATES.acquire()  # a download in the background
    user = threading.Thread(target=service.update_account, args=(account,))
    user.start()
    user.join(0.2)
    assert order == []  # waiting
    order.append('background done')
    ACCOUNT_UPDATES.release()
    user.join(5)
    assert order == ['background done', 'update']  # then updated (not skipped as a repeated click)
