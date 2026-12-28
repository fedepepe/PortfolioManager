# Today's live price of a listing (never stored): its currencies, its reuse, and the instrument chart of the Portfolio
# page ending with it
import base64
import json
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

import portfolio_manager.market_data.live as live
import portfolio_manager.storage.queries as sql
from portfolio_manager.config.accounts import Brokers, add_account

TODAY = date(2026, 6, 15)
ZURICH = 'Europe/Zurich'  # the zone of the prices of the tests


def store_closes(ticker: str, close: float, currency: str, end: str = '2026-06-12'):
    instrument_id = sql.upsert_yahoo_instrument(ticker, {'name_short': ticker, 'currency': currency})
    days = pd.bdate_range('2026-01-05', end)
    frame = pd.DataFrame({c: close for c in sql.YAHOO_PRICE_COLUMNS}, index=days)
    frame[['dividend', 'split', 'capital_gain']] = None
    sql.save_yahoo_prices(instrument_id, frame)


def at(day: date, hour: int, minute: int = 0, zone: str = ZURICH) -> pd.Timestamp:
    return pd.Timestamp(datetime(day.year, day.month, day.day, hour, minute), tz=zone)


@pytest.fixture
def prices(temp_db, monkeypatch):
    # Yahoo's latest prices, as the test sets them; the downloads counted
    source = {'prices': {}, 'downloads': 0}

    def latest_prices(tickers):
        source['downloads'] += 1
        return {t: p for t, p in source['prices'].items() if t in tickers}

    monkeypatch.setattr(live, 'latest_prices', latest_prices)
    monkeypatch.setattr(live, '_kept', {})
    return source


def test_the_live_price_in_the_currency_yahoo_reports(prices):
    # VDET.SW: labelled CHF by Yahoo, closes in USD (currency fix), live prices from its CHF line
    store_closes('VDET.SW', 41.21, 'CHF')
    sql.save_currency_fix('VDET.SW', 'CHF', 'USD', 0.0, 1)
    store_closes('CHFUSD=X', 1 / 0.8646, 'USD')
    prices['prices'] = {'VDET.SW': (35.877, at(TODAY, 14, 5))}  # no live rate: the last stored one
    result = live.live_in_currencies('VDET.SW', ['USD', 'CHF'], today=TODAY)
    assert result['CHF'] == (35.877, at(TODAY, 14, 5).to_pydatetime().astimezone().replace(tzinfo=None))
    assert result['USD'][0] == pytest.approx(41.495, abs=1e-3)
    prices['prices']['CHFUSD=X'] = (1.2, at(TODAY, 14, 4))  # a live rate is used first
    assert live.live_in_currencies('VDET.SW', ['USD'], today=TODAY)['USD'][0] == pytest.approx(35.877 * 1.2)


def test_no_live_price_outside_the_session_or_without_a_rate(prices):
    store_closes('X.L', 100.0, 'GBp')  # pence
    prices['prices'] = {'X.L': (5000.0, at(date(2026, 6, 12), 16, 30, 'Europe/London'))}  # Friday's last price
    assert live.live_in_currencies('X.L', ['GBP'], today=TODAY) == {}
    prices['prices'] = {'X.L': (5000.0, at(TODAY, 9, 0, 'UTC'))}  # shown in the PC's time zone
    local = at(TODAY, 9, 0, 'UTC').to_pydatetime().astimezone().replace(tzinfo=None)
    assert live.live_in_currencies('X.L', ['GBP', 'CHF'], today=TODAY) == {'GBP': (50.0, local)}


def test_a_live_price_is_reused_for_a_while(prices, monkeypatch):
    store_closes('Y.SW', 10.0, 'CHF')
    prices['prices'] = {'Y.SW': (11.0, pd.Timestamp.now(tz=ZURICH))}
    assert live.live_price('Y.SW', ['CHF'], download=False) == {}  # nothing downloaded yet
    first = live.live_price('Y.SW', ['CHF'])
    assert first['CHF'][0] == 11.0 and live.live_price('Y.SW', ['CHF'], download=False) == first
    assert live.live_price('Y.SW', ['CHF']) == first and prices['downloads'] == 1
    monkeypatch.setattr(live, 'KEEP_FOR', 0)
    assert live.live_price('Y.SW', ['CHF'], download=False) == {} and live.live_price('Y.SW', ['CHF']) == first
    assert prices['downloads'] == 2


def pick_instrument(client, ticker: str, account: str) -> dict:
    # the pick of an instrument in the chart's search, as the browser sends it
    deps = client.get('/_dash-dependencies').get_json()
    dep = next(d for d in deps if 'fig_instr_adj_close.figure' in d['output'])
    outputs = [o.rsplit('.', 1) for o in dep['output'].strip('.').split('...')]
    values = {'dropdown_instr': ticker, 'dropdown-portfolio': account}
    payload = {
        'output': dep['output'],
        'outputs': [{'id': i, 'property': p} for i, p in outputs],
        'inputs': [dict(i, value=values.get(i['id'])) for i in dep['inputs']],
        'state': [dict(s, value=values.get(s['id'])) for s in dep.get('state', [])],
        'changedPropIds': ['dropdown_instr.value'],
    }
    response = client.post('/_dash-update-component', data=json.dumps(payload), content_type='application/json')
    assert response.status_code == 200, response.data[:1000]
    return response.get_json()['response']


def test_the_instrument_chart_ends_with_the_live_price(prices, monkeypatch):
    import portfolio_manager.dashboard.portfolio_page as page
    from portfolio_manager.dashboard.app import app

    add_account('Portfolio CHF', Brokers.DEGIRO, currency='CHF')
    today = datetime.now().date()
    store_closes('Z.SW', 100.0, 'CHF', end=str(today - pd.Timedelta(days=1)))
    monkeypatch.setattr(page, 'is_yahoo_reachable', lambda: True)
    monkeypatch.setattr(page, 'refresh_history', lambda ticker: 'updated')
    prices['prices'] = {'Z.SW': (101.0, pd.Timestamp.now(tz=ZURICH).floor('min'))}
    trace = pick_instrument(app.server.test_client(), 'Z.SW', 'Portfolio CHF')['fig_instr_adj_close']['figure']
    [line] = trace['data']
    y = line['y']  # as plotly sends it: a packed array, or a list
    y = np.frombuffer(base64.b64decode(y['bdata']), dtype=y['dtype']) if isinstance(y, dict) else y
    assert y[-1] == 101.0 and y[-2] == 100.0
    assert line['text'][-1].endswith('(live)') and '+1.0%' in line['name']
