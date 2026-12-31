"""Countries of the holdings of an ETF, from its profile on justETF (https://www.justetf.com), by ISIN.

The profile page lists the largest countries of the fund's holdings and their weights, and its "Show more" link (an
Ajax request of the page) the rest, justETF grouping the smallest as Other; the page also gives the date of the
holdings. An ISIN that is not a fund justETF lists gets its search page instead, without countries.

The profile is a public web page, not an API: a browser's user agent and nothing else is sent, and the funds are
fetched one at a time, with a pause between two (REQUEST_PAUSE, see market_data.fund_countries).
"""

import html
import re
from dataclasses import dataclass
from datetime import date, datetime
from urllib.parse import urljoin

import requests

from portfolio_manager.analytics.country_names import NOT_LISTED

PROFILE_URL = 'https://www.justetf.com/en/etf-profile.html'
HEADERS = {
    'User-Agent': (
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36'
    ),
    'Accept-Language': 'en',
}
TIMEOUT = 20  # seconds of a request
REQUEST_PAUSE = 1.5  # seconds between the requests of two funds
OTHER = NOT_LISTED  # justETF's name of the countries it does not list (and of the rest of a list that is not complete)

_COUNTRY = re.compile(r'data-testid="tl_etf-holdings_countries_value_name"[^>]*>([^<]*)<')
_WEIGHT = re.compile(r'data-testid="tl_etf-holdings_countries_value_percentage"[^>]*>([^<]*)<')
_SHOW_MORE = re.compile(r'"u":"([^"]*loadMoreCountries[^"]*)"')
_HOLDINGS_DATE = re.compile(r'data-testid="tl_etf-holdings_reference-date"[^>]*>\s*As of\s*(\d{2}/\d{2}/\d{4})')


@dataclass(frozen=True)
class FundCountries:
    """The weights of the countries of a fund's holdings (fractions adding up to 1) and the date of the holdings."""

    weights: dict[str, float]
    holdings_date: date | None


def parse_countries(text: str) -> dict[str, float]:
    """The countries of a profile page or of its "Show more" answer and their weights (fractions), as listed."""
    countries = [html.unescape(name).strip() for name in _COUNTRY.findall(text)]
    weights = [float(weight.strip().rstrip('%')) / 100 for weight in _WEIGHT.findall(text)]
    if len(countries) != len(weights):
        raise ValueError(f'justETF countries: {len(countries)} names for {len(weights)} weights')
    return dict(zip(countries, weights, strict=True))


def parse_holdings_date(text: str) -> date | None:
    """The date of the holdings of a profile page (None if not given)."""
    match = _HOLDINGS_DATE.search(text)
    return datetime.strptime(match.group(1), '%d/%m/%Y').date() if match else None


def complete(weights: dict[str, float]) -> dict[str, float]:
    """The weights adding up to 1: the part not listed added to Other (rounding aside, a complete list adds up)."""
    rest = 1 - sum(weights.values())
    if rest > 0.0005:
        weights = {**weights, OTHER: weights.get(OTHER, 0.0) + rest}
    total = sum(weights.values())
    return {country: weight / total for country, weight in weights.items()}


def fetch_fund_countries(isin: str, session: requests.Session | None = None) -> FundCountries | None:
    """The countries of a fund's holdings from justETF, its "Show more" list included (None if justETF has no
    countries for the ISIN); raises if a request fails.
    """
    session = session or requests.Session()
    page = session.get(PROFILE_URL, params={'isin': isin}, headers=HEADERS, timeout=TIMEOUT)
    page.raise_for_status()
    weights = parse_countries(page.text)
    if not weights:
        return None
    show_more = _SHOW_MORE.search(page.text)
    if show_more:
        more = session.get(
            urljoin(page.url, show_more.group(1).replace('\\/', '/')),
            headers={
                **HEADERS,
                'Wicket-Ajax': 'true',
                'Wicket-Ajax-BaseURL': f'en/etf-profile.html?isin={isin}',
                'X-Requested-With': 'XMLHttpRequest',
            },
            timeout=TIMEOUT,
        )
        more.raise_for_status()
        weights = parse_countries(more.text) or weights  # the top countries only if the full list is not given
    return FundCountries(complete(weights), parse_holdings_date(page.text))
