# The countries of the funds from their issuers' holdings lists (no network: answers shaped like the issuers'), the
# names of the countries, and justETF as the fallback
import io
import json
from datetime import date

import pandas as pd
import pytest
import requests

from portfolio_manager.analytics.country_names import NOT_LISTED, SUPRANATIONAL, country_of_code, country_of_name
from portfolio_manager.market_data import issuers
from portfolio_manager.market_data.fund_countries import JUSTETF, CountriesReader
from portfolio_manager.market_data.justetf import FundCountries


@pytest.mark.parametrize(
    'name, issuer',
    [
        ('iShares Global HY Corp Bond UCITS ETF USD Dist', issuers.ISHARES),
        ('Vanguard USD Em Mkts Govt Bd UCITS ETF USD Dis', None),  # country of incorporation: justETF's
        ('StSt SPDR MSCI All Cntry Wld Inv Mkt UCITS ETF Acc', issuers.SPDR),
        ('Xtrackers MSCI World Information Tech UCITS ETF 1C', issuers.XTRACKERS),
        ('Global X Superdividend UCITS ETF USD Dis', None),  # country of incorporation: justETF's
        ('UBS Core MSCI World UCITS ETF hCHF acc', None),
        (None, None),
    ],
)
def test_the_issuer_whose_list_is_read_from_the_fund_name(name, issuer):
    assert issuers.fund_issuer(name) == issuer


def test_the_country_names_from_codes_and_other_spellings():
    assert country_of_code('KY') == 'Cayman Islands'
    assert country_of_code('us') == 'United States'
    assert country_of_code('MULT') == NOT_LISTED  # Bloomberg's bonds of several issuers
    assert country_of_code('ZZ') is None
    assert country_of_name('Korea (South)') == 'South Korea'
    assert country_of_name('Republic Of Korea') == 'South Korea'
    assert country_of_name('Russian Federation') == 'Russia'
    assert country_of_name('European Union') == SUPRANATIONAL
    assert country_of_name('Atlantis') is None


def test_the_weights_scaled_to_one_and_the_unknown_countries_as_other(caplog):
    weights = issuers.country_weights([('United States', 60), ('Korea (South)', 20), ('Atlantis', 10), (None, 10)], 'X')
    assert weights == pytest.approx({'United States': 0.6, 'South Korea': 0.2, NOT_LISTED: 0.2})
    assert 'Atlantis' in caplog.text


def ishares_answer(rows: list[tuple]) -> dict:
    points = {
        'countryOfRisk': {'formattedValue': [r[0] for r in rows]},
        'assetClass': {'formattedValue': [r[1] for r in rows]},
        'holdingPercent': {'value': [r[2] for r in rows]},
        'asOfDate': {'value': 20261229},
    }
    return {'componentsByNameMap': {'holdings': {'containersByNameMap': {'all': {'dataPointsByNameMap': points}}}}}


def test_ishares_countries_of_risk_without_the_cash_and_the_futures():
    rows = [
        ('United States', 'Fixed Income', 70.0),
        ('France', 'Fixed Income', 20.0),
        ('Ireland', 'Money Market', 1.0),
        ('European Union', 'Cash', 0.5),
        ('-', 'Futures', 0.0),
        ('Guernsey', 'Other', 10.0),  # a listed investment trust: a holding
    ]
    fund = issuers.parse_ishares(ishares_answer(rows), 'HYLD')
    assert fund.weights == pytest.approx({'United States': 0.7, 'France': 0.2, 'Guernsey': 0.1})
    assert fund.holdings_date == date(2026, 12, 29)


def test_vanguard_codes_without_the_currency_contracts():
    items = [
        {
            'bloombergIsoCountry': 'US',
            'marketValuePercentage': 50,
            'securityType': 'FI.CORP',
            'effectiveDate': '2026-11-30',
        },
        {
            'bloombergIsoCountry': 'KY',
            'marketValuePercentage': 30,
            'securityType': 'FI.CORP',
            'effectiveDate': '2026-11-30',
        },
        {'bloombergIsoCountry': 'MULT', 'marketValuePercentage': 20, 'securityType': 'FI.CORP'},
        {'bloombergIsoCountry': None, 'marketValuePercentage': 1.2, 'securityType': 'CT.FOREX'},
        {'bloombergIsoCountry': 'US', 'marketValuePercentage': 0.6, 'securityType': 'CRNY'},
        {'bloombergIsoCountry': 'US', 'marketValuePercentage': -0.2, 'securityType': 'DE.COMM'},
    ]
    fund = issuers.parse_vanguard(items, 'V3GH')
    assert fund.weights == pytest.approx({'United States': 0.5, 'Cayman Islands': 0.3, NOT_LISTED: 0.2})
    assert fund.holdings_date == date(2026, 11, 30)


def excel(rows: list[list]) -> bytes:
    buffer = io.BytesIO()
    pd.DataFrame(rows).to_excel(buffer, header=False, index=False)
    return buffer.getvalue()


def test_spdr_trade_countries_without_the_lines_of_no_country():
    content = excel(
        [
            ['Fund Name:', 'SPDR MSCI ACWI IMI'],
            ['Holdings As Of:', '29-Dec-2026'],
            [None, None],
            ['ISIN', 'Security Name', 'Percent of Fund', 'Trade Country Name'],
            ['US0378331005', 'Apple Inc.', 60, 'United States'],
            ['KR7005930003', 'Samsung', 40, 'Korea (South)'],
            ['Unassigned', 'USD:CAD 20260915', -0.01, 'Unassigned'],
            [None, 'EMINI S&P MAR27', 0.2, None],
        ]
    )
    fund = issuers.parse_spdr(content, 'SPYI')
    assert fund.weights == pytest.approx({'United States': 0.6, 'South Korea': 0.4})
    assert fund.holdings_date == date(2026, 12, 29)


def test_xtrackers_countries_without_the_cash_and_the_futures():
    content = excel(
        [
            ['Although information in this document...'],
            [None, 'Name', 'Country', 'Type of Security', 'Weighting'],
            [1, 'Apple Inc', 'United States', 'Equities', 0.9],
            [2, 'ASML', 'Netherlands', 'Equities', 0.1],
            [3, 'EURO CURRENCY', '-', 'Cash', 0.002],
            [4, 'MSCI WORLD INDEX MAR27', 'Germany', 'Future', 0.01],
        ]
    )
    fund = issuers.parse_xtrackers(content, 'XDWT', date(2026, 12, 31))
    assert fund.weights == pytest.approx({'United States': 0.9, 'Netherlands': 0.1})
    assert fund.holdings_date == date(2026, 12, 31)  # the day of the fetch


def test_global_x_codes_without_the_cash_and_the_notes():
    text = (
        'AS_OF_DATE,NAME,NET_ASSETS,ISIN,COUNTRY\n'
        '2026-12-29,NORDIC AMERICAN TANKERS LTD,2,BMG657731060,BM\n'
        '2026-12-29,PARK HOTELS & RESORTS INC,6,US7005171050,US\n'
        '2026-12-29,CASH,0.65,,\n'
        '2026-12-29,OTHER PAYABLE & RECEIVABLES,-0.34,,\n'
        'The information is provided for...,,,,\n'
    )
    fund = issuers.parse_global_x(text, 'UDIV')
    assert fund.weights == pytest.approx({'United States': 0.75, 'Bermuda': 0.25})
    assert fund.holdings_date == date(2026, 12, 29)


class FakeIssuers:
    def __init__(self, answer):
        self.answer = answer

    def countries(self, isin, issuer):
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


ISSUER_FUND = FundCountries({'United States': 1.0}, date(2026, 12, 29))
JUSTETF_FUND = FundCountries({'United States': 0.8, NOT_LISTED: 0.2}, date(2026, 11, 30))


@pytest.mark.parametrize(
    'name, issuer_answer, expected',
    [
        ('iShares Global HY Corp Bond', ISSUER_FUND, (issuers.ISHARES, ISSUER_FUND)),
        ('iShares MSCI World CHF Hedged', None, (JUSTETF, JUSTETF_FUND)),  # the issuer has no such fund
        ('iShares MSCI World CHF Hedged', requests.HTTPError('500'), (JUSTETF, JUSTETF_FUND)),  # its list not read
        ('UBS Core MSCI World', ISSUER_FUND, (JUSTETF, JUSTETF_FUND)),  # an issuer not read: justETF
    ],
)
def test_the_issuer_first_then_justetf(monkeypatch, name, issuer_answer, expected):
    import portfolio_manager.market_data.fund_countries as fund_countries

    monkeypatch.setattr(fund_countries, 'fetch_fund_countries', lambda isin, session: JUSTETF_FUND)
    reader = CountriesReader(pause=0)
    reader.issuers = FakeIssuers(issuer_answer)
    assert reader('IE1', name) == expected


def test_the_issuers_requests_spaced(monkeypatch):
    sleeps = []
    monkeypatch.setattr(issuers.time, 'sleep', sleeps.append)

    class Session:
        def request(self, method, url, **kwargs):
            response = requests.Response()
            response.status_code = 200
            return response

    reader = issuers.IssuerHoldings(Session(), pause=1.5)
    reader._request('GET', 'https://example.com/1')
    reader._request('GET', 'https://example.com/2')
    assert len(sleeps) == 1 and 0 < sleeps[0] <= 1.5


def test_ishares_holdings_from_the_swiss_site_when_the_uk_one_fails():
    asked = []

    class Session:
        def request(self, method, url, params=None, **kwargs):
            asked.append(params and params.get('targetSite'))
            response = requests.Response()
            response.url = url
            if params and params.get('component') == 'holdings':
                response.status_code = 500 if params['targetSite'] == 'ishares-uk' else 200
                response._content = json.dumps(ishares_answer([('Japan', 'Equity', 1.0)])).encode()
            else:  # the index of the funds
                response.status_code = 200
                response._content = json.dumps(
                    {'1': {'isin': {'r': 'IE00B8BVCK12'}, 'portfolioId': {'r': 251407}}}
                ).encode()
            return response

    reader = issuers.IssuerHoldings(Session(), pause=0)
    assert reader.countries('IE00B8BVCK12', issuers.ISHARES).weights == {'Japan': 1.0}
    assert reader.countries('IE0000000000', issuers.ISHARES) is None  # not an iShares fund
    assert asked == [None, 'ishares-uk', 'ishares-ch']
