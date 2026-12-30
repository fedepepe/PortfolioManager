import threading
import time

import pandas as pd

import portfolio_manager.brokers.degiro.charts as charts


def test_the_charts_are_downloaded_at_the_same_time_and_stored_in_order(monkeypatch):
    # 20 products whose charts take 50 ms each: downloaded CHART_DOWNLOADS at a time, each thread with its own fetcher
    product_info_df = pd.DataFrame(
        {'id': range(1, 21), 'vwd_id': range(101, 121), 'vwd_identifier_type': 'issueid', 'name': 'x'},
        index=range(1, 21),
    )
    fetchers, running, most = set(), [0], [0]
    lock = threading.Lock()

    class Fetcher:
        def __init__(self, user_token):
            fetchers.add(threading.get_ident())

    def fetch(chart_fetcher, vwd_id, period, resolution):
        with lock:
            running[0] += 1
            most[0] = max(most[0], running[0])
        time.sleep(0.05)
        with lock:
            running[0] -= 1
        if vwd_id == 105:  # a product without chart
            return pd.DataFrame()
        return pd.DataFrame({'price': [float(vwd_id)]}, index=pd.DatetimeIndex(['2026-12-29']))

    stored = []
    monkeypatch.setattr(charts, 'ChartFetcher', Fetcher)
    monkeypatch.setattr(charts, 'fetch_hist_data_single', fetch)
    monkeypatch.setattr(charts, 'insert_degiro_hist', lambda product_id, df: stored.append((product_id, df.iloc[0, 0])))

    class Conn:
        def get_client_details(self):
            return {'data': {'id': 1}}

    started = time.monotonic()
    chart_df = charts.fetch_charts(degiro_conn=Conn(), product_info_df=product_info_df)
    assert time.monotonic() - started < 0.05 * 20 / 2  # not one by one
    assert 1 < most[0] <= charts.CHART_DOWNLOADS
    assert 1 < len(fetchers) <= charts.CHART_DOWNLOADS  # one fetcher per download thread
    # each chart stored once, in the order of the products, by the calling thread
    assert stored == [(i, 100.0 + i) for i in range(1, 21) if i != 5]
    assert list(chart_df.columns) == [i for i in range(1, 21) if i != 5]
