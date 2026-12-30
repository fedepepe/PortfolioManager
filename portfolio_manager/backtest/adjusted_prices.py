"""Adjusted prices of the portfolio and benchmark instruments, from the Yahoo Finance history stored in the database.

Online, the listing of each instrument is searched once and its history brought up to date (new days only); offline,
or if a download fails, the stored history is used. During an update (yahoo_prices_ahead), the stored listings are
brought up to date from its start, while the broker's records download.
"""

import logging
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from typing import NamedTuple

import pandas as pd

from portfolio_manager.analytics.instruments import (
    DegiroPrices,
    products_to_search,
    save_listing,
    search_product_listing,
    stored_adjusted_prices,
)
from portfolio_manager.brokers.degiro.products import load_portfolio_products
from portfolio_manager.config.account_settings import Benchmark
from portfolio_manager.config.accounts import Account
from portfolio_manager.market_data.history import ListingSearches, refresh_histories, search_listing, store_listing
from portfolio_manager.market_data.yahoo import is_yahoo_reachable
from portfolio_manager.storage.queries import (
    query_degiro_yahoo_map,
    save_benchmark_tickers,
)

logger = logging.getLogger(__name__)

_ahead: dict[str, Future] = {}  # by account: the stored listings brought up to date during its update


@contextmanager
def yahoo_prices_ahead(account: Account, benchmark_tickers: list[str]) -> Iterator[None]:
    """Within it (an update of the account), the stored Yahoo listings of its products and of its benchmark are
    brought up to date in the background from the start, while the broker's records download; get_portfolio_adj_prices
    and get_benchmark_adj_prices wait for them instead of downloading them again. Ends once they are done.
    """
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='yahoo-ahead') as executor:
        _ahead[account.name] = executor.submit(_refresh_stored_listings, account, benchmark_tickers)
        try:
            yield
        finally:
            _ahead.pop(account.name, None)


def _refresh_stored_listings(account: Account, benchmark_tickers: list[str]) -> dict[str, str]:
    # the stored listings of the products of an account and of its benchmark brought up to date (see refresh_histories)
    if not is_yahoo_reachable():
        return {}
    products = query_degiro_yahoo_map(load_portfolio_products(account)['id'].to_list()).values()
    return refresh_histories(sorted(set(products) | set(benchmark_tickers)))


def _bring_up_to_date(account: Account, tickers: list[str]) -> list[str]:
    """Bring stored listings up to date (see refresh_histories), unless done ahead in the update of the account (see
    yahoo_prices_ahead; when that failed, logged, they are brought up to date now); what was done for each.
    """
    ahead = {}
    if (future := _ahead.get(account.name)) is not None:
        try:
            ahead = future.result()
        except Exception as e:
            logger.warning('Yahoo Finance prices of %s not brought up to date ahead: %s', account.name, e)
    done = refresh_histories([ticker for ticker in tickers if ticker not in ahead])
    return [ahead[ticker] if ticker in ahead else done[ticker] for ticker in tickers]


class AdjPrices(NamedTuple):
    """Adjusted prices of the products of an account and where they come from."""

    prices: pd.DataFrame  # date x product id, account currency; products without adjusted prices are missing
    summary: str  # where the prices come from, for logs and the dashboard


def _store_new_listing(ticker: str):
    # a listing found for a product stored with its information and history (a failed download is logged: its
    # history is downloaded at the next update)
    try:
        store_listing(ticker)
    except Exception as e:
        logger.warning('Yahoo Finance download failed for %s: %s', ticker, e)


def get_portfolio_adj_prices(account: Account) -> AdjPrices:
    """Adjusted prices of the products of an account, in the account currency. Each product has its own Yahoo Finance
    listing (its line on its exchange first, checked on the stored Degiro prices, see search_product_listing):
    searched when due (never searched, failed, not found a while ago), otherwise brought up to date; products without
    a listing are left out.
    """
    products_df = load_portfolio_products(account=account)
    online = is_yahoo_reachable()
    ticker_by_product = query_degiro_yahoo_map(products_df['id'].to_list())
    results = []
    if online:
        to_search = set(products_to_search(products_df)['id'])
        searches, stored, degiro_prices = ListingSearches(), set(), DegiroPrices()
        for product in products_df.itertuples():
            if product.id not in to_search:
                continue
            listing = search_product_listing(product, searches, degiro_prices)
            if listing.status != 'failed' or product.id not in ticker_by_product:
                save_listing(product.id, listing)
            results.append(listing.status)
            if listing.ticker is not None:
                _store_new_listing(listing.ticker)
                ticker_by_product[product.id] = listing.ticker
                stored.add(listing.ticker)
        results += _bring_up_to_date(account, sorted(set(ticker_by_product.values()) - stored))

    base_df = stored_adjusted_prices(account, sorted(set(ticker_by_product.values())))
    prices = pd.DataFrame({p: base_df[t] for p, t in ticker_by_product.items() if t in base_df.columns})
    missing = [p for p in products_df['id'].astype(int) if p not in prices.columns]
    summary = _summary(online, results, base_df, missing)
    logger.info('%s adjusted prices: %s', account.name, summary)
    return AdjPrices(prices=prices, summary=summary)


def _summary(online: bool, results: list[str], base_df: pd.DataFrame, missing: list) -> str:
    # where the prices come from, e.g. "online: 14 updated, 1 found; 1 with unadjusted Degiro prices"
    counts = pd.Series(results, dtype=object).value_counts()
    parts = [', '.join(f'{n} {r}' for r, n in counts.items())] if online and results else []
    if not online and not base_df.empty:
        parts.append(f'{base_df.shape[1]} from the database (until {base_df.index[-1]:%Y-%m-%d})')
    if missing:
        parts.append(f'{len(set(missing))} with unadjusted Degiro prices')
    return f'{"online" if online else "offline"}: {"; ".join(parts)}'


def get_benchmark_adj_prices(account: Account, benchmark: Benchmark) -> pd.DataFrame:
    """Adjusted prices of the instruments of a benchmark, in the account currency: date x label, in the order of the
    instruments (an instrument without a listing is an empty column). The listing found for an instrument is kept.
    """
    online = is_yahoo_reachable()
    tickers, found, to_refresh = {}, {}, []
    for component in benchmark.components:
        ticker = component.ticker
        if online and ticker is None:
            try:
                ticker = search_listing(search=component.search, ticker=component.label)
            except Exception as e:  # any download problem: searched again next time
                logger.warning('Yahoo Finance search failed for %s: %s', component.search, e)
            if ticker is not None:
                found[component.label] = ticker
        elif online:
            to_refresh.append(ticker)
        if ticker is not None:
            tickers[component.label] = ticker
    _bring_up_to_date(account, list(dict.fromkeys(to_refresh)))
    if found:
        save_benchmark_tickers(account.name, found)
    base_df = stored_adjusted_prices(account, sorted(set(tickers.values())))
    labels = [c.label for c in benchmark.components]
    prices = pd.DataFrame({label: base_df[t] for label, t in tickers.items() if t in base_df.columns})
    return prices.reindex(columns=labels)
