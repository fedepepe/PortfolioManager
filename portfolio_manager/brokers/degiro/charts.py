"""Degiro price charts of the portfolio products and of the exchange rates."""

import logging
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import date
from enum import Enum

import pandas as pd
from degiro_connector.quotecast.models.chart import Chart, ChartRequest, Interval
from degiro_connector.quotecast.tools.chart_fetcher import ChartFetcher, SeriesFormatter
from degiro_connector.trading.api import API

from portfolio_manager.brokers.degiro.connection import get_degiro_connection
from portfolio_manager.brokers.degiro.products import fetch_product_info
from portfolio_manager.config.accounts import Account
from portfolio_manager.config.settings import DATA_DIR, FX_RATES_CHART_FILE_NAME, PRODUCTS_CHART_FILE_NAME
from portfolio_manager.storage.files import save_stored_to_excel
from portfolio_manager.storage.queries import (
    insert_degiro_hist,
    query_account_product_ids,
    query_currency_pairs,
    query_degiro_hist,
    query_degiro_hist_products,
    query_fx_pairs_read,
    query_products,
    save_fx_pairs_read,
)

logger = logging.getLogger(__name__)


class ChartType(str, Enum):
    """Chart series available from Degiro."""

    PRICE = 'price'
    OHLC = 'ohlc'
    VOLUME = 'volume'


FULL_PERIOD = Interval.P10Y  # Degiro's longest chart period: the whole history of a product


class DegiroChartError(Exception):
    """Degiro answered a chart request with an error (e.g. access denied to the chart of a product)."""


def fetch_chart(chart_fetcher: ChartFetcher, vwd_id: int, period: Interval = FULL_PERIOD) -> pd.DataFrame:
    """Fetch the daily price, ohlc and volume series of one product in a single request; empty if Degiro did not
    answer, DegiroChartError if it answered with an error.
    """
    chart_request = ChartRequest(
        culture='en-US',
        period=period,
        requestid='1',
        resolution=Interval.P1D,
        series=[f'{chart_type.value}:issueid:{int(vwd_id)}' for chart_type in ChartType],
        tz='Europe/Paris',
    )
    # the raw answer: an error answer is not a chart, and the library would log its failed parsing as fatal
    response = chart_fetcher.get_chart(chart_request=chart_request, raw=True)
    hist_df = pd.DataFrame()
    if response is None:
        return hist_df
    # an error answer for the whole request, or for each series (e.g. access denied to the chart of the product)
    if 'error' in response:
        raise DegiroChartError(response['error'])
    series = response.get('series') or []
    errors = [s.get('error') for s in series if s.get('type') == 'error']
    if series and len(errors) == len(series):
        raise DegiroChartError(errors[0])
    data = Chart.model_validate(obj={**response, 'series': [s for s in series if s.get('type') != 'error']})
    for series in data.series:
        # some products return empty series, which the formatter cannot parse
        if series.times is None or not series.data or not SeriesFormatter.is_timeseries(series=series):
            continue
        df = SeriesFormatter.format(series=series).to_pandas().set_index('timestamp')
        hist_df = pd.concat([hist_df, df], axis=1)
    if not hist_df.empty:
        hist_df.index = pd.to_datetime(hist_df.index).normalize()
    return hist_df


def fetch_hist_data_single(chart_fetcher: ChartFetcher, vwd_id: int, period: Interval) -> pd.DataFrame:
    """Fetch price, ohlc and volume series of one product in a single request (see fetch_chart); empty, with a
    warning, if Degiro answered with an error.
    """
    try:
        return fetch_chart(chart_fetcher, vwd_id, period=period)
    except DegiroChartError as e:
        logger.warning('Degiro chart of vwd id %s unavailable: %s', vwd_id, e)
        return pd.DataFrame()


def fetch_charts(
    degiro_conn: API | None = None,
    product_ids: list[int] | None = None,
    product_info_df: pd.DataFrame | None = None,
    since: date | None = None,
):
    """Download the charts of the products into the database, over ten years; with since, the products with a stored
    history over the shortest period covering it (see chart_period): their older stored days are kept. With since (an
    update), their chart ids are those of the stored product details (refreshed earlier in the update, for the
    products of the account), if all are stored; otherwise, and without since, Degiro is asked for them.
    """
    if degiro_conn is None:
        degiro_conn = get_degiro_connection()
    if product_info_df is None and since is not None:
        product_info_df = _stored_product_info(product_ids)
    if product_info_df is None:
        product_info_df = fetch_product_info(degiro_conn=degiro_conn, product_ids=product_ids)
    user_token = degiro_conn.get_client_details()['data']['id']
    # a product without an issueid takes the vwd id of a product of the same name that has one
    with_issueid = product_info_df['vwd_identifier_type'] == 'issueid'
    for prod_id in product_info_df.index[~with_issueid]:
        same_name = product_info_df['name'] == product_info_df.loc[prod_id, 'name']
        vwd_id_found = product_info_df.loc[same_name & with_issueid, 'vwd_id']
        if not vwd_id_found.empty:
            product_info_df.loc[prod_id, 'vwd_id'] = int(vwd_id_found.iloc[0])
    # only the products with a vwd id
    product_info_df = product_info_df[product_info_df['vwd_id'].notna()]
    product_ids = product_info_df['id'].astype(int).to_list()
    vwd_ids = [product_info_df.loc[prod_id, 'vwd_id'] for prod_id in product_ids]
    periods = [FULL_PERIOD] * len(product_ids)
    if since is not None:
        stored, recent = query_degiro_hist_products(product_ids), chart_period(since)
        periods = [recent if product_id in stored else FULL_PERIOD for product_id in product_ids]
        logger.info(
            'Degiro charts: %d over %s, %d over %s',
            periods.count(recent),
            recent.name,
            len(periods) - periods.count(recent),
            FULL_PERIOD.name,
        )
    histories = _fetch_histories(user_token, list(zip(vwd_ids, periods, strict=True)))
    for hist_df, product_id in zip(histories, product_ids, strict=True):
        if not hist_df.empty:
            insert_degiro_hist(product_id=product_id, df=hist_df)


def charts_file_name(account: Account, chart_name: str) -> str:
    """Excel copy of the saved charts (prices) of an account."""
    return f'{account.name}_{chart_name}_{ChartType.PRICE.value}'


def _chart_product_ids(account: Account, chart_name: str) -> list[int]:
    # products of the account, or the currency pairs (exchange rates)
    if chart_name == FX_RATES_CHART_FILE_NAME:
        return sorted(query_currency_pairs().values())
    return query_account_product_ids(account.name)


# charts downloaded at the same time (e.g. the 55 exchange rates: about 30 s one by one)
CHART_DOWNLOADS = 8


# the periods Degiro charts can be asked for (it takes no start day), with the days they cover at least
CHART_PERIODS = [
    (Interval.P1W, 7),
    (Interval.P1M, 28),
    (Interval.P3M, 89),
    (Interval.P6M, 181),
    (Interval.P1Y, 365),
    (Interval.P3Y, 3 * 365),
    (Interval.P5Y, 5 * 365),
]


def _stored_product_info(product_ids: list[int]) -> pd.DataFrame | None:
    # the stored details of the products (their chart ids), None unless all of them are stored
    stored = query_products(product_id=product_ids)
    return stored if set(product_ids) <= set(stored['id']) else None


def chart_period(since: date) -> Interval:
    """The shortest chart period covering the days since a day (ten years beyond five)."""
    days = (date.today() - since).days
    return next((period for period, covered in CHART_PERIODS if covered >= days), FULL_PERIOD)


def _fetch_histories(user_token: int, requests: list[tuple[int, Interval]]) -> Iterator[pd.DataFrame]:
    """The charts of the products (vwd id, period), in their order, downloaded CHART_DOWNLOADS at a time (see
    fetch_hist_data_single); each download thread with its own connection.
    """
    local = threading.local()

    def fetch(request: tuple[int, Interval]) -> pd.DataFrame:
        if not hasattr(local, 'fetcher'):
            local.fetcher = ChartFetcher(user_token=user_token)
        vwd_id, period = request
        return fetch_hist_data_single(chart_fetcher=local.fetcher, vwd_id=vwd_id, period=period)

    with ThreadPoolExecutor(max_workers=CHART_DOWNLOADS, thread_name_prefix='degiro-chart') as pool:
        yield from pool.map(fetch, requests)


def fetch_account_charts(account: Account, degiro_conn: API | None = None, since: date | None = None):
    """Download the price charts of the products of an account and the exchange rate charts into the database, in
    one batch (the first request on each download connection takes about 0.25 s: the few rates use those of the
    prices), with their Excel copies. With since (an update), only the recent part of the stored ones (see
    fetch_charts) and, of the exchange rates, only the pairs the last update of the account read (see
    recording_fx_pairs): the weekly full download (without since) downloads them all, as the first update of an account.
    """
    product_ids = sorted(set(query_account_product_ids(account.name)) | set(_fx_chart_ids(account, since)))
    if product_ids:
        fetch_charts(degiro_conn=degiro_conn, product_ids=product_ids, since=since)
    _save_charts_copy(account, PRODUCTS_CHART_FILE_NAME)
    _save_charts_copy(account, FX_RATES_CHART_FILE_NAME)


def _fx_chart_ids(account: Account, since: date | None) -> list[int]:
    # the currency pairs to download (see fetch_account_charts)
    pairs = query_currency_pairs()
    read = query_fx_pairs_read(account.name) if since is not None else None
    return sorted(pairs.values()) if read is None else sorted(pairs[pair] for pair in read if pair in pairs)


def _save_charts_copy(account: Account, chart_name: str):
    save_stored_to_excel(
        lambda: load_portfolio_charts(account, chart_name=chart_name), charts_file_name(account, chart_name), DATA_DIR
    )


def load_portfolio_charts(account: Account, chart_name: str = PRODUCTS_CHART_FILE_NAME) -> pd.DataFrame:
    """Saved prices of the charts of an account: date x product id (products with data only)."""
    chart_df = query_degiro_hist(_chart_product_ids(account, chart_name), columns=ChartType.PRICE.value)
    chart_df.index.name, chart_df.columns.name = None, None
    return chart_df


_recording = threading.local()  # the currency pairs read in the update running in this thread (recording_fx_pairs)


@contextmanager
def recording_fx_pairs(account: Account) -> Iterator[None]:
    """Within it (an update of the account, in this thread), the currency pairs its exchange rates are computed from
    are recorded (see load_fx_rates); once it succeeded, they are saved as the pairs its next update downloads (see
    fetch_account_charts). A failed update keeps the saved ones.
    """
    read: set[str] = set()
    _recording.read = read
    try:
        yield
    finally:
        _recording.read = None
    save_fx_pairs_read(account.name, sorted(read))


# currencies through which a rate is computed when no pair links two currencies
CROSS_CURRENCIES = ('EUR', 'USD')


def exchange_rate(
    pair_prices: pd.DataFrame, currency: str, base: str, read: set[str] | None = None
) -> pd.Series | None:
    """Price of one unit of a currency in the base currency, from the prices of the currency pairs ({base}/{quote}
    columns): the direct pair, the inverse pair, or a cross rate through EUR or USD; None without any. The pairs it is
    computed from are added to read, if given.
    """

    def from_pair(first: str, second: str) -> tuple[pd.Series, list[str]] | None:
        if f'{first}/{second}' in pair_prices:
            return pair_prices[f'{first}/{second}'], [f'{first}/{second}']
        if f'{second}/{first}' in pair_prices:
            return 1.0 / pair_prices[f'{second}/{first}'], [f'{second}/{first}']
        return None

    found = from_pair(currency, base)
    for via in CROSS_CURRENCIES:
        if found is not None:
            break
        if via in (currency, base):
            continue
        to_via, from_via = from_pair(currency, via), from_pair(via, base)
        if to_via is not None and from_via is not None:
            found = to_via[0].mul(from_via[0]), to_via[1] + from_via[1]
    if found is None:
        return None
    if read is not None:
        read.update(found[1])
    return found[0].rename(f'{currency}/{base}')


def load_fx_rates(
    account: Account,
    curr_foreign_lst: list[str],
    index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Exchange rates of the foreign currencies to the account currency ({currency}/{base}), with a column of ones for
    the base currency.
    """
    # only the pairs a rate can be computed from: between the currencies, the base and the cross currencies
    wanted = {*curr_foreign_lst, account.currency, *CROSS_CURRENCIES}
    pairs = {pair: pid for pair, pid in query_currency_pairs().items() if set(pair.split('/')) <= wanted}
    if pairs:
        pair_prices = query_degiro_hist(sorted(pairs.values()), columns=ChartType.PRICE.value)
        pair_prices.index.name, pair_prices.columns.name = None, None
    else:
        pair_prices = pd.DataFrame()
    pair_prices = pair_prices.rename(columns={product_id: pair for pair, product_id in pairs.items()})
    rates = []
    for cur in curr_foreign_lst:
        rate = exchange_rate(pair_prices, currency=cur, base=account.currency, read=getattr(_recording, 'read', None))
        if rate is None:
            logger.warning('Missing foreign exchange historical time series for %s/%s', cur, account.currency)
        else:
            rates.append(rate)
    fx_rates_df = pd.concat(rates, axis=1) if rates else pd.DataFrame(index=index)
    # dummy column of ones for domestic currency
    fx_rates_df[f'{account.currency}/{account.currency}'] = 1.0
    fx_rates_df.index = pd.to_datetime(fx_rates_df.index)
    return fx_rates_df
