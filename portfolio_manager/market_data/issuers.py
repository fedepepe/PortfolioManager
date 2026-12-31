"""Countries of the holdings of an ETF from its issuer's daily holdings list: iShares, SPDR and Xtrackers (the other
funds' come from justETF, market_data.justetf).

Each issuer lists every holding with its country: the weights by country are those of the holdings, the cash and the
derivatives (currency forwards, futures, swaps) left out and the rest scaled to add up to 1. A holding of no country
(Vanguard's bonds of several issuers) or of a country name not known counts as justETF's Other (shown as Unknown).

The countries are those of the risk (where a company or a borrower does its business), as iShares, SPDR and Xtrackers
give them. Vanguard's and Global X's lists can be read too, but give mostly the country of incorporation (the Cayman
Islands or Bermuda for companies working in China or in shipping): their funds' countries come from justETF
(READ_ISSUERS; a choice to review).

The addresses and the queries of the lists are those of the ucits-etf-issuer-holdings library (MIT License, Copyright
(c) 2026 Dylan Merigaud, https://pypi.org/project/ucits-etf-issuer-holdings), fetched here with requests. They are
public web pages and files, not APIs: a browser's user agent and nothing else is sent, with a pause between two
requests (REQUEST_PAUSE).
"""

import io
import json
import logging
import re
import time
import warnings
from collections import defaultdict
from collections.abc import Callable, Iterable
from datetime import date, datetime

import pandas as pd
import requests

from portfolio_manager.analytics.country_names import NOT_LISTED, country_of_code, country_of_name
from portfolio_manager.market_data.justetf import HEADERS, REQUEST_PAUSE, TIMEOUT, FundCountries

logger = logging.getLogger(__name__)

ISHARES, VANGUARD, SPDR, XTRACKERS, GLOBAL_X = 'iShares', 'Vanguard', 'SPDR', 'Xtrackers', 'Global X'
# the issuer of a fund, from its name (as the brokers write it)
ISSUER_NAMES = {
    ISHARES: re.compile(r'\biShares\b', re.I),
    VANGUARD: re.compile(r'\bVanguard\b', re.I),
    SPDR: re.compile(r'\bSPDR\b', re.I),
    XTRACKERS: re.compile(r'\bXtrackers\b', re.I),
    GLOBAL_X: re.compile(r'\bGlobal X\b', re.I),
}
# the issuers whose lists are read: those giving the country of risk (Vanguard and Global X give the country of
# incorporation: their funds' countries from justETF, a choice to review)
READ_ISSUERS = {ISHARES, SPDR, XTRACKERS}
NO_COUNTRY = {'', '-', 'unassigned', 'n/a', 'nan'}  # the country of the cash and derivative lines, in some lists

ISHARES_INDEX_URL = (
    'https://www.ishares.com/varnish-api/blk-product-screener-server/api/v1/product-screener/product-data'
)
ISHARES_INDEX_PARAMS = {'country': 'de', 'language': 'de', 'siteName': 'de-ishares-v2', 'userType': 'individual'}
ISHARES_HOLDINGS_URL = (
    'https://www.ishares.com/varnish-api/uk-retail01-product-data/product-data/api/v2/get-product-data'
)
ISHARES_HOLDINGS_PARAMS = {
    'appSubType': 'ISHARES',
    'appType': 'PRODUCT_PAGE',
    'component': 'holdings',
    'userType': 'individual',
    'excludeContent': 'true',
    'includeConfig': 'false',
}
# the sites asked for the holdings, in turn (a fund sold in Switzerland only, e.g. a CHF hedged one, is not on the UK
# site); both in English
ISHARES_SITES = [{'targetSite': 'ishares-uk', 'locale': 'en_GB'}, {'targetSite': 'ishares-ch', 'locale': 'en_CH'}]
ISHARES_HOLDINGS_PATH = ('componentsByNameMap', 'holdings', 'containersByNameMap', 'all', 'dataPointsByNameMap')
# iShares' asset classes of the cash and the derivatives (lower case: a part of the name)
ISHARES_LEFT_OUT = ('cash', 'money market', 'future', 'forward', 'swap', 'fx', 'option', 'derivative')

VANGUARD_PRODUCTS_URL = 'https://www.de.vanguard/professionell/anlageprodukte'
VANGUARD_GRAPHQL_URL = 'https://www.de.vanguard/gpx/graphql'
VANGUARD_HEADERS = {'Content-Type': 'application/json', 'X-Consumer-ID': 'de7'}
VANGUARD_FUNDS_QUERY = (
    'query FundsQuery($portIds: [String!]!) { funds(portIds: $portIds) { portId profile { portId fundFullName '
    'fundCurrency identifiers(altIds: ["ISIN"]) { altId altIdCode altIdValue } } } }'
)
VANGUARD_HOLDINGS_QUERY = (
    'query FundsHoldingsQuery($portIds: [String!], $securityTypes: [String!], $lastItemKey: String) { '
    'borHoldings(portIds: $portIds) { holdings(limit: 1500, securityTypes: $securityTypes, lastItemKey: $lastItemKey) '
    '{ items { marketValuePercentage securityType effectiveDate bloombergIsoCountry } totalHoldings lastItemKey } } }'
)
VANGUARD_MAX_PAGES = 20  # pages of 1,500 holdings
# Vanguard's security types of the cash and the derivatives (currency forwards and spots, currencies, futures)
VANGUARD_LEFT_OUT = ('CT.', 'CRNY', 'DE.', 'MM')
_VANGUARD_STATE = re.compile(r'<script id="serverApp-state"[^>]*>(.*?)</script>', re.S)

SPDR_FINDER_URL = 'https://www.ssga.com/bin/v1/ssmp/fund/fundfinder'
SPDR_FINDER_PARAMS = {'country': 'de', 'language': 'de', 'role': 'individual', 'product': 'etfs', 'ui': 'fund-finder'}
SPDR_HOLDINGS_URL = 'https://www.ssga.com/library-content/products/fund-data/etfs/emea/holdings-daily-emea-en-{}.xlsx'

XTRACKERS_HOLDINGS_URL = 'https://etf.dws.com/etfdata/export/GBR/ENG/excel/product/constituent/{}/'
# Xtrackers' types of the cash and the derivatives (lower case: a part of the name)
XTRACKERS_LEFT_OUT = ('cash', 'future', 'forward', 'swap', 'option')

GLOBAL_X_SITEMAP_URL = 'https://globalxetfs.eu/sitemap.xml'
GLOBAL_X_FUND_URL = 'https://globalxetfs.eu/en/funds/{}'
GLOBAL_X_HOLDINGS_URL = 'https://globalxetfs.eu/api/funds/{}/topholdingscsv'  # all the holdings, despite its name
_ISIN = re.compile(r'\b[A-Z]{2}[A-Z0-9]{9}\d\b')
_ISO_DATE = re.compile(r'\d{4}-\d{2}-\d{2}')
_GLOBAL_X_FUND = re.compile(r'globalxetfs\.eu/(?:en/)?funds/([a-z0-9-]+)')


def fund_issuer(name: str | None) -> str | None:
    """The issuer of a fund whose holdings list is read (READ_ISSUERS), from its name (None if another)."""
    issuer = next((issuer for issuer, pattern in ISSUER_NAMES.items() if name and pattern.search(name)), None)
    return issuer if issuer in READ_ISSUERS else None


def country_weights(lines: Iterable[tuple[str | None, float]], fund: str) -> dict[str, float]:
    """The weights by country (fractions adding up to 1) of the holdings (country, weight in any unit), the cash and
    derivatives already left out; a country not known counts as Other (logged).
    """
    weights, not_known = defaultdict(float), set()
    for country, weight in lines:
        if country is None:
            country = NOT_LISTED
        elif country != NOT_LISTED and country_of_name(country) is None:
            not_known.add(country)
            country = NOT_LISTED
        weights[country_of_name(country) or country] += weight
    if not_known:
        logger.warning('Countries of %s: not known, counted as Other: %s', fund, ', '.join(sorted(not_known)))
    total = sum(weights.values())
    if total <= 0:
        raise ValueError(f'{fund}: no holdings')
    return {country: weight / total for country, weight in sorted(weights.items(), key=lambda x: -x[1]) if weight}


def _named(name) -> str | None:
    """A country written as a name, None for the cash and derivative lines without one."""
    name = '' if name is None or (isinstance(name, float) and pd.isna(name)) else str(name).strip()
    return None if name.lower() in NO_COUNTRY else name


def _coded(code) -> str | None:
    """The country of an ISO code (Other for Bloomberg's codes of no country), None for a line without one."""
    code = _named(code)
    return None if code is None else (country_of_code(code) or code)


def _excel_table(content: bytes, header: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The rows above the table of a holdings file and the table, whose header row holds the column header."""
    with warnings.catch_warnings():  # the issuers' files have no default style: openpyxl warns of it
        warnings.simplefilter('ignore', UserWarning)
        raw = pd.read_excel(io.BytesIO(content), header=None, dtype=str)
    row = next((i for i, values in raw.iterrows() if header in values.values), None)
    if row is None:
        raise ValueError(f'no {header} column')
    table = raw.iloc[row + 1 :].copy()
    table.columns = raw.iloc[row]
    return raw.iloc[:row], table


class IssuerHoldings:
    """Reads the countries of funds from their issuers' holdings lists, keeping the issuers' indexes of their funds
    for the funds read after (one instance for one pass over the funds).
    """

    def __init__(self, session: requests.Session | None = None, pause: float = REQUEST_PAUSE):
        self.session = session or requests.Session()
        self.pause = pause
        self._last_request = 0.0
        self._ishares_index: dict[str, str] | None = None
        self._vanguard_index: dict[str, str] | None = None
        self._spdr_index: dict[str, str] | None = None
        self._global_x_index: dict[str, str] = {}
        self._global_x_slugs: list[str] | None = None

    def countries(self, isin: str, issuer: str) -> FundCountries | None:
        """The countries of a fund's holdings from its issuer's list (None if the issuer has no fund of this ISIN)."""
        read: Callable[[str], FundCountries | None] = {
            ISHARES: self._ishares,
            VANGUARD: self._vanguard,
            SPDR: self._spdr,
            XTRACKERS: self._xtrackers,
            GLOBAL_X: self._global_x,
        }[issuer]
        return read(isin)

    def _request(self, method: str, url: str, **kwargs) -> requests.Response:
        wait = self._last_request + self.pause - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        try:
            response = self.session.request(method, url, headers={**HEADERS, **kwargs.pop('headers', {})},
                                            timeout=TIMEOUT, **kwargs)  # fmt: skip
        finally:
            self._last_request = time.monotonic()
        response.raise_for_status()
        return response

    # iShares: the index of the funds by ISIN gives a fund's portfolio id, the holdings its countries of risk

    def _ishares(self, isin: str) -> FundCountries | None:
        if self._ishares_index is None:
            index = self._request('GET', ISHARES_INDEX_URL, params=ISHARES_INDEX_PARAMS).json()
            self._ishares_index = {
                str(_raw(fund.get('isin'))): str(_raw(fund.get('portfolioId')))
                for fund in index.values()
                if isinstance(fund, dict) and _raw(fund.get('isin')) and _raw(fund.get('portfolioId'))
            }
        portfolio_id = self._ishares_index.get(isin)
        if portfolio_id is None:
            return None
        for n, site in enumerate(ISHARES_SITES):
            params = {**ISHARES_HOLDINGS_PARAMS, **site, 'portfolioId': portfolio_id}
            try:
                return parse_ishares(self._request('GET', ISHARES_HOLDINGS_URL, params=params).json(), isin)
            except requests.HTTPError:  # not on this site (an error 500): the next one
                if n == len(ISHARES_SITES) - 1:
                    raise
        return None

    # Vanguard: the funds' page gives the ids of the funds, a query their ISINs, another the holdings (in pages)

    def _vanguard(self, isin: str) -> FundCountries | None:
        if self._vanguard_index is None:
            page = self._request('GET', VANGUARD_PRODUCTS_URL)
            state = _VANGUARD_STATE.search(page.text)
            if state is None:
                raise ValueError('Vanguard: no list of the funds')
            node = json.loads(state.group(1))
            for key in ('_angular_initial_state', ':items', 'root', ':items', 'site-config', 'portIds'):
                node = node[key]
            ids = [i.strip() for i in node.split(',') if i.strip()]
            funds = self._vanguard_query('FundsQuery', VANGUARD_FUNDS_QUERY, {'portIds': ids})['funds']
            self._vanguard_index = {
                identifier['altIdValue']: fund['portId']
                for fund in funds
                for identifier in ((fund.get('profile') or {}).get('identifiers') or [])
                if identifier.get('altIdValue')
            }
        port_id = self._vanguard_index.get(isin)
        if port_id is None:
            return None
        items, key = [], None
        for _ in range(VANGUARD_MAX_PAGES):
            variables = {'portIds': [port_id], 'lastItemKey': key}
            holdings = self._vanguard_query('FundsHoldingsQuery', VANGUARD_HOLDINGS_QUERY, variables)['borHoldings']
            page = holdings[0]['holdings']
            items += page['items']
            key = page.get('lastItemKey')
            if not key:
                break
        return parse_vanguard(items, isin)

    def _vanguard_query(self, operation: str, query: str, variables: dict) -> dict:
        body = {'operationName': operation, 'variables': variables, 'query': query}
        answer = self._request('POST', VANGUARD_GRAPHQL_URL, headers=VANGUARD_HEADERS, json=body).json()
        if not answer.get('data'):
            raise ValueError(f'Vanguard {operation}: {answer.get("errors")}')
        return answer['data']

    # SPDR: the fund finder gives a fund's ticker, which names its daily holdings file

    def _spdr(self, isin: str) -> FundCountries | None:
        if self._spdr_index is None:
            finder = self._request('GET', SPDR_FINDER_URL, params=SPDR_FINDER_PARAMS).json()
            self._spdr_index = {}
            for fund in _dicts_with(finder, 'fundTicker'):  # a fund's ISINs are among its search keywords
                for fund_isin in _ISIN.findall(str(fund.get('keywords') or '')):
                    self._spdr_index.setdefault(fund_isin, fund['fundTicker'])
        ticker = self._spdr_index.get(isin)
        if ticker is None:
            return None
        slug = ticker.replace('^', '').strip().lower().replace(' ', '-')
        return parse_spdr(self._request('GET', SPDR_HOLDINGS_URL.format(slug)).content, isin)

    # Xtrackers: the holdings file of a fund by ISIN

    def _xtrackers(self, isin: str) -> FundCountries | None:
        try:
            content = self._request('GET', XTRACKERS_HOLDINGS_URL.format(isin)).content
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code == 404:
                return None
            raise
        return parse_xtrackers(content, isin, date.today())

    # Global X: the fund pages (from the sitemap) give the ISIN of each fund, the fund's holdings file its countries

    def _global_x(self, isin: str) -> FundCountries | None:
        if self._global_x_slugs is None:
            sitemap = self._request('GET', GLOBAL_X_SITEMAP_URL).text
            self._global_x_slugs = list(dict.fromkeys(_GLOBAL_X_FUND.findall(sitemap)))
        while isin not in self._global_x_index and self._global_x_slugs:
            slug = self._global_x_slugs.pop(0)
            page = self._request('GET', GLOBAL_X_FUND_URL.format(slug)).text
            for fund_isin in set(re.findall(r'"isin\\?"\s*:\s*\\?"([A-Z]{2}[A-Z0-9]{9}\d)', page)):
                self._global_x_index.setdefault(fund_isin, slug)
        slug = self._global_x_index.get(isin)
        if slug is None:
            return None
        return parse_global_x(self._request('GET', GLOBAL_X_HOLDINGS_URL.format(slug)).text, isin)


def _raw(value):
    """A value of iShares' index, given as {"r": raw, "d": displayed} or as is."""
    return value.get('r') if isinstance(value, dict) else value


def _dicts_with(node, key: str):
    """The dictionaries holding a key, anywhere in a JSON document."""
    if isinstance(node, dict):
        if key in node:
            yield node
        for value in node.values():
            yield from _dicts_with(value, key)
    elif isinstance(node, list):
        for value in node:
            yield from _dicts_with(value, key)


def parse_ishares(answer: dict, fund: str) -> FundCountries:
    """The countries of risk of iShares' holdings (the cash and derivatives left out) and their date."""
    node = answer
    for key in ISHARES_HOLDINGS_PATH:
        node = (node or {}).get(key)
    if not node:
        raise ValueError(f'iShares {fund}: no holdings')
    countries = node['countryOfRisk']['formattedValue']
    classes = node['assetClass']['formattedValue']
    weights = node['holdingPercent']['value']
    lines = [
        (_named(country), float(weight))
        for country, asset_class, weight in zip(countries, classes, weights, strict=True)
        if weight is not None and not any(part in str(asset_class).lower() for part in ISHARES_LEFT_OUT)
    ]
    as_of = (node.get('asOfDate') or {}).get('value')
    holdings_date = datetime.strptime(str(as_of), '%Y%m%d').date() if as_of else None
    return FundCountries(country_weights(lines, f'iShares {fund}'), holdings_date)


def parse_vanguard(items: list[dict], fund: str) -> FundCountries:
    """The countries of Vanguard's holdings (the cash and derivatives left out) and their date."""
    lines = [
        (_coded(item.get('bloombergIsoCountry')) or NOT_LISTED, float(item['marketValuePercentage']))
        for item in items
        if item.get('marketValuePercentage') is not None
        and not str(item.get('securityType') or '').startswith(VANGUARD_LEFT_OUT)
    ]
    dates = sorted(str(item['effectiveDate'])[:10] for item in items if item.get('effectiveDate'))
    return FundCountries(country_weights(lines, f'Vanguard {fund}'), date.fromisoformat(dates[-1]) if dates else None)


def parse_spdr(content: bytes, fund: str) -> FundCountries:
    """The trade countries of SPDR's holdings (the lines of no country, cash and derivatives, left out) and their
    date.
    """
    top, table = _excel_table(content, 'Trade Country Name')
    weights = pd.to_numeric(table['Percent of Fund'], errors='coerce')
    lines = [
        (_named(country), weight)
        for country, weight in zip(table['Trade Country Name'], weights, strict=True)
        if pd.notna(weight) and _named(country) is not None
    ]
    as_of = next((row[1] for _, row in top.iterrows() if str(row[0]).strip().startswith('Holdings As Of')), None)
    holdings_date = datetime.strptime(str(as_of).strip(), '%d-%b-%Y').date() if as_of else None
    return FundCountries(country_weights(lines, f'SPDR {fund}'), holdings_date)


def parse_xtrackers(content: bytes, fund: str, fetched_on: date) -> FundCountries:
    """The countries of Xtrackers' holdings (the cash and derivatives left out); the file is the day's and gives no
    date: the day it was fetched.
    """
    _, table = _excel_table(content, 'Type of Security')
    weights = pd.to_numeric(table['Weighting'], errors='coerce')
    lines = [
        (_named(country), weight)
        for country, kind, weight in zip(table['Country'], table['Type of Security'], weights, strict=True)
        if pd.notna(weight)
        and _named(country) is not None
        and not any(part in str(kind).lower() for part in XTRACKERS_LEFT_OUT)
    ]
    return FundCountries(country_weights(lines, f'Xtrackers {fund}'), fetched_on)


def parse_global_x(text: str, fund: str) -> FundCountries:
    """The countries of Global X's holdings (the lines of no country, cash and currencies, left out) and their date."""
    table = pd.read_csv(io.StringIO(text))
    lines = [
        (_coded(country), float(weight))
        for country, weight in zip(table['COUNTRY'], table['NET_ASSETS'], strict=True)
        if pd.notna(weight) and _coded(country) is not None
    ]
    dates = sorted(d for d in table['AS_OF_DATE'].astype(str) if _ISO_DATE.fullmatch(d))  # not the notes at the end
    return FundCountries(country_weights(lines, f'Global X {fund}'), date.fromisoformat(dates[-1]) if dates else None)
