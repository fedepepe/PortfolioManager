import pytest
from sqlalchemy import create_engine, insert

import portfolio_manager.storage.queries as sql
from portfolio_manager.storage.db import Base
from portfolio_manager.storage.models import DegiroYahooMap, Product, YahooInstrument

INSTRUMENTS = {
    'HYLD.L': {
        'name_long': 'iShares Global High Yield Corp Bond UCITS ETF USD (Dist)',
        'isin': 'IE00B74DQ490',
        'currency': 'USD',
    },
    'HYLA.L': {'name_long': 'iShares Global High Yield Corp Bond UCITS ETF', 'isin': 'IE00BYWZ0440', 'currency': 'USD'},
    'IWDC.SW': {
        'name_long': 'iShares MSCI World CHF Hedged UCITS ETF (Acc)',
        'isin': 'IE00B8BVCK12',
        'currency': 'CHF',
    },
    'XYZ': {'name_short': 'Short name only 50% fund', 'isin': 'US0000000001', 'currency': 'USD'},
    'SHYG.AS': {
        'name_long': 'iShares Global High Yield Corp Bond UCITS ETF',
        'isin': 'IE00B74DQ490',
        'currency': 'EUR',
    },
}
# Degiro products by their symbols: the high yield fund trades as GHYG, at Degiro, on two exchanges
PRODUCTS = [
    {'id': 101, 'symbol': 'GHYG', 'isin': 'IE00B74DQ490', 'name': 'iShares Global HY Corp Bond'},
    {'id': 102, 'symbol': 'GHYG', 'isin': 'IE00B74DQ490', 'name': 'iShares Global HY Corp Bond'},
    {'id': 103, 'symbol': 'GHYGX', 'isin': 'IE00BYWZ0440', 'name': 'another fund'},
]


@pytest.fixture
def instruments_db(monkeypatch):
    # in-memory database with a few synthetic instruments (the ISIN: of the Degiro products mapped to them), used
    # instead of the project database
    engine = create_engine('sqlite://')
    Base.metadata.create_all(engine, tables=[YahooInstrument.__table__, DegiroYahooMap.__table__, Product.__table__])
    columns = ['name_long', 'name_short', 'currency']
    rows = [{'ticker': t, **{c: info.get(c) for c in columns}} for t, info in INSTRUMENTS.items()]
    mapping = [
        {'product_id': n, 'ticker': t, 'isin': info['isin'], 'status': 'found'}
        for n, (t, info) in enumerate(INSTRUMENTS.items())
    ]
    with engine.begin() as connection:
        connection.execute(insert(YahooInstrument), rows)
        connection.execute(insert(DegiroYahooMap), mapping)
        connection.execute(insert(Product), PRODUCTS)
    monkeypatch.setattr(sql, 'engine', engine)


def search(text):
    return sql.search_yahoo_finance_instruments(text)


def test_ticker_prefix(instruments_db):
    assert search('hyl')['ticker'].tolist() == ['HYLA.L', 'HYLD.L']


def test_isin_prefix(instruments_db):
    assert search('ie00b8bv')['ticker'].tolist() == ['IWDC.SW']


def test_name_contains_from_three_characters(instruments_db):
    assert search('msci world')['ticker'].tolist() == ['IWDC.SW']
    assert search('ms').empty


def test_short_name_used_without_long_name(instruments_db):
    assert search('XYZ')['name'].tolist() == ['Short name only 50% fund']


def test_wildcards_are_taken_literally(instruments_db):
    assert search('50%')['ticker'].tolist() == ['XYZ']
    assert search('_').empty


def test_ticker_matches_first_and_limit(instruments_db):
    result = sql.search_yahoo_finance_instruments('i', limit=2)  # tickers starting with "I", then ISINs
    assert result['ticker'].tolist() == ['IWDC.SW', 'HYLA.L']


def test_blank_text(instruments_db):
    assert search('  ').empty


def test_degiro_symbol_gives_every_listing_of_the_fund(instruments_db):
    # the symbol matches exactly (GHYGX is another fund), in any case
    assert search('ghyg')['ticker'].tolist() == ['HYLD.L', 'SHYG.AS']
    assert search('GHYGX')['ticker'].tolist() == ['HYLA.L']


def test_the_portfolio_page_keeps_the_listings_found_by_a_degiro_symbol(instruments_db):
    # the dropdown filters the options by their search text in the browser: it must contain the typed text
    from portfolio_manager.dashboard.portfolio_page import search_instruments

    options = search_instruments('ghyg', None, None)
    assert [o['value'] for o in options] == ['HYLD.L', 'SHYG.AS']
    assert all('ghyg' in o['search'].lower() for o in options)
