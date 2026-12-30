"""Degiro price charts of the portfolio products and of the exchange rates."""

import logging
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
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
from portfolio_manager.storage.files import save_df_to_excel
from portfolio_manager.storage.queries import (
    insert_degiro_hist,
    query_account_product_ids,
    query_currency_pairs,
    query_degiro_hist,
    query_degiro_hist_products,
)

logger = logging.getLogger(__name__)


class ChartType(str, Enum):
    """Chart series available from Degiro."""

    PRICE = 'price'
    OHLC = 'ohlc'
    VOLUME = 'volume'


class DegiroChartError(Exception):
    """Degiro answered a chart request with an error (e.g. access denied to the chart of a product)."""


def fetch_chart(
    chart_fetcher: ChartFetcher,
    vwd_id: int,
    period: Interval = Interval.P10Y,
    resolution: Interval = Interval.P1D,
) -> pd.DataFrame:
    """Fetch price, ohlc and volume series of one product in a single request; empty if Degiro did not answer,
    DegiroChartError if it answered with an error.
    """
    chart_request = ChartRequest(
        culture='en-US',
        period=period,
        requestid='1',
        resolution=resolution,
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


def fetch_hist_data_single(
    chart_fetcher: ChartFetcher,
    vwd_id: int,
    period: Interval = Interval.P10Y,
    resolution: Interval = Interval.P1D,
) -> pd.DataFrame:
    """Fetch price, ohlc and volume series of one product in a single request (see fetch_chart); empty, with a
    warning, if Degiro answered with an error.
    """
    try:
        return fetch_chart(chart_fetcher, vwd_id, period=period, resolution=resolution)
    except DegiroChartError as e:
        logger.warning('Degiro chart of vwd id %s unavailable: %s', vwd_id, e)
        return pd.DataFrame()


def fetch_charts(
    degiro_conn: API | None = None,
    product_ids: int | list[int] | None = None,
    product_info_df: pd.DataFrame | None = None,
    chart_type: ChartType = ChartType.PRICE,
    period: Interval | None = Interval.P10Y,
    resolution: Interval | None = Interval.P1D,
    return_df: bool = True,
    since: date | None = None,
) -> pd.DataFrame:
    """All historical data is stored into the database; the chart_type column is returned if return_df is True. With
    since, the products with a stored history are downloaded over the shortest period covering it (see chart_period):
    their older stored days are kept; the others over period.
    """
    if degiro_conn is None:
        degiro_conn = get_degiro_connection()
    if product_info_df is None:
        if isinstance(product_ids, int):
            product_ids = [product_ids]
        # GET PRODUCT INFO
        product_info_df = fetch_product_info(degiro_conn=degiro_conn, product_ids=product_ids)
    else:
        product_ids = product_info_df['id'].astype(int).to_list()
    # ESTABLISH CONNECTION
    client_details_table = degiro_conn.get_client_details()
    user_token = client_details_table['data']['id']
    # FETCH DATA
    chart_df = pd.DataFrame()
    if not all([s == 'issueid' for s in product_info_df['vwd_identifier_type'].to_list()]):
        for prod_id in product_info_df.index:
            if product_info_df.loc[prod_id, 'vwd_identifier_type'] != 'issueid':
                vwd_id_found = product_info_df.loc[
                    (product_info_df['name'] == product_info_df.loc[prod_id, 'name'])
                    & (product_info_df['vwd_identifier_type'] == 'issueid'),
                    'vwd_id',
                ]
                if not vwd_id_found.empty:
                    product_info_df.loc[prod_id, 'vwd_id'] = int(vwd_id_found.iloc[0])
    # restrict product_info_df to entries with a valid vwd_id
    product_info_df = product_info_df[product_info_df['vwd_id'].notna()]
    product_ids = product_info_df['id'].astype(int).to_list()
    vwd_ids = [product_info_df.loc[prod_id, 'vwd_id'] for prod_id in product_ids]
    periods = [period] * len(product_ids)
    if since is not None:
        stored, recent = query_degiro_hist_products(product_ids), chart_period(since)
        periods = [recent if product_id in stored else period for product_id in product_ids]
        logger.info(
            'Degiro charts: %d over %s, %d over %s',
            periods.count(recent),
            recent.name,
            len(periods) - periods.count(recent),
            period.name,
        )
    histories = _fetch_histories(user_token, list(zip(vwd_ids, periods, strict=True)), resolution=resolution)
    for hist_df, product_id in zip(histories, product_ids, strict=True):
        if hist_df.empty:
            continue
        insert_degiro_hist(product_id=product_id, df=hist_df)
        if return_df and chart_type.value in hist_df:
            chart_df = pd.concat([chart_df, hist_df[chart_type.value].rename(product_id)], axis=1)
    return chart_df.sort_index()


def charts_file_name(account: Account, chart_name: str, chart_type: ChartType = ChartType.PRICE) -> str:
    """Excel copy of the saved charts of an account."""
    return f'{account.name}_{chart_name}_{chart_type.value}'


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


def chart_period(since: date) -> Interval:
    """The shortest chart period covering the days since a day (ten years beyond five)."""
    days = (date.today() - since).days
    return next((period for period, covered in CHART_PERIODS if covered >= days), Interval.P10Y)


def _fetch_histories(
    user_token: int, requests: list[tuple[int, Interval]], resolution: Interval
) -> Iterator[pd.DataFrame]:
    """The charts of the products (vwd id, period), in their order, downloaded CHART_DOWNLOADS at a time (see
    fetch_hist_data_single); each download thread with its own connection.
    """
    local = threading.local()

    def fetch(request: tuple[int, Interval]) -> pd.DataFrame:
        if not hasattr(local, 'fetcher'):
            local.fetcher = ChartFetcher(user_token=user_token)
        vwd_id, period = request
        return fetch_hist_data_single(chart_fetcher=local.fetcher, vwd_id=vwd_id, period=period, resolution=resolution)

    with ThreadPoolExecutor(max_workers=CHART_DOWNLOADS, thread_name_prefix='degiro-chart') as pool:
        yield from pool.map(fetch, requests)


def fetch_portfolio_charts(
    account: Account,
    degiro_conn: API | None = None,
    chart_name: str = PRODUCTS_CHART_FILE_NAME,
    since: date | None = None,
):
    """Download the price charts of the products of an account (or of the exchange rates) into the database, with an
    Excel copy; with since, only the recent part of the stored ones (see fetch_charts).
    """
    fetch_charts(
        degiro_conn=degiro_conn, product_ids=_chart_product_ids(account, chart_name), return_df=False, since=since
    )
    save_df_to_excel(
        df=load_portfolio_charts(account, chart_name=chart_name),
        file_name=charts_file_name(account, chart_name),
        folder_name=DATA_DIR,
    )


def load_portfolio_charts(
    account: Account, chart_name: str = PRODUCTS_CHART_FILE_NAME, chart_type: ChartType = ChartType.PRICE
) -> pd.DataFrame:
    """Saved charts of an account: date x product id (products with data only)."""
    chart_df = query_degiro_hist(_chart_product_ids(account, chart_name), columns=chart_type.value)
    chart_df.index.name, chart_df.columns.name = None, None
    return chart_df


def fetch_fx_charts(account: Account, degiro_conn: API | None = None, since: date | None = None):
    """Download the exchange rate charts into the database, with an Excel copy (see fetch_portfolio_charts)."""
    fetch_portfolio_charts(account, degiro_conn=degiro_conn, chart_name=FX_RATES_CHART_FILE_NAME, since=since)


# currencies through which a rate is computed when no pair links two currencies
CROSS_CURRENCIES = ('EUR', 'USD')


def exchange_rate(pair_prices: pd.DataFrame, currency: str, base: str) -> pd.Series | None:
    """Price of one unit of a currency in the base currency, from the prices of the currency pairs ({base}/{quote}
    columns): the direct pair, the inverse pair, or a cross rate through EUR or USD; None without any.
    """

    def from_pair(first: str, second: str) -> pd.Series | None:
        if f'{first}/{second}' in pair_prices:
            return pair_prices[f'{first}/{second}']
        if f'{second}/{first}' in pair_prices:
            return 1.0 / pair_prices[f'{second}/{first}']
        return None

    rate = from_pair(currency, base)
    for via in CROSS_CURRENCIES:
        if rate is not None:
            break
        if via in (currency, base):
            continue
        to_via, from_via = from_pair(currency, via), from_pair(via, base)
        if to_via is not None and from_via is not None:
            rate = to_via.mul(from_via)
    return None if rate is None else rate.rename(f'{currency}/{base}')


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
        rate = exchange_rate(pair_prices, currency=cur, base=account.currency)
        if rate is None:
            logger.warning('Missing foreign exchange historical time series for %s/%s', cur, account.currency)
        else:
            rates.append(rate)
    fx_rates_df = pd.concat(rates, axis=1) if rates else pd.DataFrame(index=index)
    # dummy column of ones for domestic currency
    fx_rates_df[f'{account.currency}/{account.currency}'] = 1.0
    fx_rates_df.index = pd.to_datetime(fx_rates_df.index)
    return fx_rates_df
