"""The countries of the holdings of the funds held, kept in the database: from the fund's issuer when this reads its
holdings list (market_data.issuers: iShares, SPDR, Xtrackers), from justETF otherwise
(market_data.justetf), and from justETF too if the issuer has no such fund or its list could not be read.

A fund's countries are fetched when it has none yet and again every REFRESH_EVERY; a fund whose countries are found
nowhere is tried again as rarely. A failed request saves nothing.
"""

import logging
import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timedelta

import requests

from portfolio_manager.market_data.issuers import IssuerHoldings, fund_issuer
from portfolio_manager.market_data.justetf import REQUEST_PAUSE, FundCountries, fetch_fund_countries
from portfolio_manager.storage.queries import query_fund_countries_fetches, save_fund_countries

logger = logging.getLogger(__name__)

JUSTETF = 'justETF'
REFRESH_EVERY = timedelta(days=30)  # the countries of a fund fetched again after this


def due_funds(isins: list[str], now: datetime) -> list[str]:
    """The funds whose countries were never fetched, or last fetched REFRESH_EVERY ago or more."""
    fetches = query_fund_countries_fetches(isins)
    return [
        isin for isin in isins if isin not in fetches.index or now - fetches.at[isin, 'fetched_at'] >= REFRESH_EVERY
    ]


class CountriesReader:
    """Reads the countries of funds, from their issuers or justETF (one instance for one pass over the funds)."""

    def __init__(self, pause: float = REQUEST_PAUSE):
        self.session = requests.Session()
        self.issuers = IssuerHoldings(self.session, pause)

    def __call__(self, isin: str, name: str | None) -> tuple[str, FundCountries | None]:
        """Where the countries of a fund come from and the countries (None if justETF has none either)."""
        issuer = fund_issuer(name)
        if issuer is not None:
            try:
                found = self.issuers.countries(isin, issuer)
            except (requests.RequestException, ValueError, KeyError, TypeError, IndexError) as e:
                logger.warning('Countries of %s not read from %s (%s): from justETF', isin, issuer, e)
            else:
                if found is not None:
                    return issuer, found
                logger.info('%s has no fund %s: its countries from justETF', issuer, isin)
        return JUSTETF, fetch_fund_countries(isin, self.session)


def update_fund_countries(
    funds: dict[str, str | None],
    now: datetime | None = None,
    fetch: Callable[[str, str | None], tuple[str, FundCountries | None]] | None = None,
    pause: float = REQUEST_PAUSE,
    before_each: Callable[[], None] | None = None,
) -> dict[str, int]:
    """Fetch and save the countries of the funds (ISIN: name), one at a time (before_each, if given, called before
    each); returns how many were found (by source), not found and failed.
    """
    fetch = fetch or CountriesReader(pause)
    counts = Counter()
    for n, (isin, name) in enumerate(funds.items()):
        if n:
            time.sleep(pause)
        if before_each is not None:
            before_each()
        try:
            source, found = fetch(isin, name)
        except (requests.RequestException, ValueError) as e:  # tried again later: nothing saved
            logger.warning('Countries of %s not fetched: %s', isin, e)
            counts['failed'] += 1
            continue
        if found is None:
            save_fund_countries(isin, None, None, now or datetime.now(), None)
            counts['not found'] += 1
        else:
            save_fund_countries(isin, found.weights, found.holdings_date, now or datetime.now(), source)
            counts[source] += 1
    return dict(counts)
