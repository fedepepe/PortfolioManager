"""Tables of the SQLite database."""

import os

from sqlalchemy import (
    Boolean,
    Column,
    Date,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    inspect,
)

from portfolio_manager.config.settings import DATA_DIR
from portfolio_manager.storage.db import Base, engine


# Degiro product catalog table
class Product(Base):
    """Degiro product catalog."""

    __tablename__ = 'products'
    active = Column(Boolean)
    buy_order_types = Column(String)
    category = Column(String)
    close_price = Column(Float)
    close_price_date = Column(Date)
    contract_size = Column(Float)  # fractional for bonds (e.g. 0.01); declared INTEGER in older databases
    currency = Column(String)
    exchange_id = Column(Integer)
    feed_quality = Column(String)
    feed_quality_secondary = Column(String)
    id = Column(Integer, primary_key=True)
    is_shortable = Column(Boolean)
    isin = Column(String)
    name = Column(String)
    only_eod_prices = Column(Boolean)
    order_book_depth = Column(Float)
    order_book_depth_secondary = Column(Float)
    order_time_types = Column(String)
    product_bit_types = Column(String)
    product_type = Column(String)
    product_type_id = Column(Integer)
    quality_switch_free = Column(Boolean)
    quality_switch_free_secondary = Column(Boolean)
    quality_switchable = Column(Boolean)
    quality_switchable_secondary = Column(Boolean)
    sell_order_types = Column(String)
    strike_price = Column(Float)
    symbol = Column(String)
    tradable = Column(Boolean)
    vwd_id = Column(Integer)
    vwd_id_secondary = Column(Integer)
    vwd_identifier_type = Column(String)
    vwd_identifier_type_secondary = Column(String)
    vwd_module_id = Column(Integer)
    vwd_module_id_secondary = Column(Integer)
    __table_args__ = (UniqueConstraint('id', name='_id_unique'),)


# Degiro historical market data table (one row per product and day)
# volume is stored as reported by Degiro's chart API (unit not verified)
class DegiroHistData(Base):
    """Degiro daily history (OHLC, price, volume) per product."""

    __tablename__ = 'degiro_hist'
    id = Column(Integer, primary_key=True)
    product_id = Column(Integer, nullable=False)
    date = Column(Date, nullable=False)
    open = Column(Float)
    high = Column(Float)
    low = Column(Float)
    close = Column(Float)
    price = Column(Float)
    volume = Column(Float)
    __table_args__ = (Index('ix_degiro_hist_product_date', 'product_id', 'date', unique=True),)


# Degiro transactions of each account (columns in the order Degiro returns them)
class DegiroTransaction(Base):
    """Degiro transactions (trades) of an account."""

    __tablename__ = 'degiro_transactions'
    account = Column(String, primary_key=True)
    id = Column(Integer, primary_key=True)
    date = Column(DateTime, nullable=False)
    auto_fx_fee_in_base_currency = Column(Float)
    buysell = Column(String)
    counter_party = Column(String)
    executing_entity_id = Column(String)
    fee_in_base_currency = Column(Float)
    fx_rate = Column(Float)
    gross_fx_rate = Column(Float)
    nett_fx_rate = Column(Float)
    order_type_id = Column(Integer)
    price = Column(Float)
    product_id = Column(Integer, nullable=False)
    quantity = Column(Integer)
    total = Column(Float)
    total_fees_in_base_currency = Column(Float)
    total_in_base_currency = Column(Float)
    total_plus_all_fees_in_base_currency = Column(Float)
    total_plus_fee_in_base_currency = Column(Float)
    transfered = Column(Boolean)
    trading_venue = Column(String)
    transaction_type_id = Column(Integer)


# Degiro cash movements of each account: deposits, dividends, fees, currency conversions, ...
class DegiroCashMovement(Base):
    """Degiro cash movements of an account."""

    __tablename__ = 'degiro_cash_movements'
    account = Column(String, primary_key=True)
    id = Column(Integer, primary_key=True)
    date = Column(DateTime, nullable=False)
    balance = Column(String)
    change = Column(Float)
    currency = Column(String)
    description = Column(String)
    product_id = Column(Integer)
    type = Column(String)
    value_date = Column(DateTime)


# Yahoo Finance instruments (listings): information refreshed at their first download
class YahooInstrument(Base):
    """A Yahoo Finance listing and its information, as Yahoo reports it (the ISIN of a fund comes from Degiro: see
    degiro_yahoo_map).
    """

    __tablename__ = 'yahoo_instruments'
    id = Column(Integer, primary_key=True)
    ticker = Column(String, nullable=False, unique=True)
    name_short = Column(String)
    name_long = Column(String)
    currency = Column(String)  # as Yahoo reports it: GBp, ZAc and ILA are hundredths of GBP, ZAR and ILS
    quote_type = Column(String)
    exchange = Column(String)
    market = Column(String)
    region = Column(String)
    # the start of the last download of its prices that worked (see market_data.freshness.due_listings)
    downloaded_at = Column(DateTime)


# Yahoo Finance daily history, one row per instrument and day: prices adjusted for splits (not for dividends), and
# the corporate actions of the day (dividends and capital gains per share, split ratio); the adjusted close is computed
# from them
class YahooPrice(Base):
    """Yahoo Finance daily prices and corporate actions of an instrument."""

    __tablename__ = 'yahoo_prices'
    instrument_id = Column(Integer, primary_key=True)
    date = Column(Date, primary_key=True)
    open = Column(Float)
    high = Column(Float)
    low = Column(Float)
    close = Column(Float)
    volume = Column(Float)
    dividend = Column(Float)
    split = Column(Float)
    capital_gain = Column(Float)
    __table_args__ = {'sqlite_with_rowid': False}  # the key is the table: no separate index


# Instruments of the Markets page, in the order of the page (starting data: config.markets)
class MarketInstrumentEntry(Base):
    """An instrument of the Markets page."""

    __tablename__ = 'market_instruments'
    ticker = Column(String, primary_key=True)  # Yahoo Finance listing
    group = Column(String, nullable=False)  # block of rows of the page
    label = Column(String, nullable=False)
    position = Column(Integer, nullable=False)


# Instruments of the Tactical Asset Allocation research (starting data: config.taa)
class TaaInstrumentEntry(Base):
    """An instrument of the Tactical Asset Allocation research."""

    __tablename__ = 'taa_instruments'
    ticker = Column(String, primary_key=True)  # Yahoo Finance listing
    group = Column(String, nullable=False)  # equity indices, sectors, bonds, commodities, currencies, ...
    label = Column(String, nullable=False)
    position = Column(Integer, nullable=False)
    active = Column(Boolean, nullable=False)  # paused: the stored data is kept, no longer updated


# Members of the stock indices of the Tactical Asset Allocation research, as listed by Wikipedia: today's members, and
# the former ones seen in an earlier list (current false)
class IndexMember(Base):
    """A stock of an index: its Yahoo Finance ticker, name and sector, whether it is a member of the latest list, and
    when it was first and last seen in a list.
    """

    __tablename__ = 'index_members'
    index_name = Column(String, primary_key=True)  # S&P 500, SMI, Euro Stoxx 50
    ticker = Column(String, primary_key=True)  # Yahoo Finance listing
    name = Column(String)
    sector = Column(String)
    current = Column(Boolean, nullable=False)
    first_seen = Column(Date, nullable=False)
    last_seen = Column(Date, nullable=False)


# Changes of the members of a stock index, as listed by Wikipedia (S&P 500: "Historical components of the S&P 500")
class IndexChange(Base):
    """A change of an index on its effective date: the stock added and/or the stock removed (Yahoo Finance tickers)."""

    __tablename__ = 'index_changes'
    id = Column(Integer, primary_key=True)
    index_name = Column(String, nullable=False)
    date = Column(Date, nullable=False)  # effective date: the added stock is a member from this day
    added = Column(String)
    added_name = Column(String)
    removed = Column(String)
    removed_name = Column(String)
    reason = Column(String)


# Interest rate series of the Tactical Asset Allocation research (starting data: config.taa)
class TaaRateSeriesEntry(Base):
    """An interest rate series: where it is downloaded from (source and its code there)."""

    __tablename__ = 'taa_rate_series'
    key = Column(String, primary_key=True)  # key of its values in interest_rates
    label = Column(String, nullable=False)
    currency = Column(String, nullable=False)
    tenor = Column(String, nullable=False)  # O/N, 3M, 2Y, ...
    source = Column(String, nullable=False)  # ECB, SNB, BoE, BIS, Yahoo (config.taa.RateSources)
    code = Column(String, nullable=False)
    position = Column(Integer, nullable=False)
    active = Column(Boolean, nullable=False)  # paused: the stored values are kept, no longer updated


# Interest rates of the Tactical Asset Allocation research (series in taa_rate_series), one row per series and day, as
# decimals (0.025 for 2.5%)
class InterestRate(Base):
    """A value of an interest rate series."""

    __tablename__ = 'interest_rates'
    series = Column(String, primary_key=True)  # key of the series (taa_rate_series)
    date = Column(Date, primary_key=True)
    value = Column(Float, nullable=False)
    __table_args__ = {'sqlite_with_rowid': False}  # the key is the table: no separate index


# ETF catalog of each account: the most traded ETFs and their performance metrics in the account currency
class EtfCatalogEntry(Base):
    """One ETF of the catalog of an account."""

    __tablename__ = 'etf_catalog'
    account = Column(String, primary_key=True)
    ticker = Column(String, primary_key=True)  # Yahoo Finance listing
    rank = Column(Integer, nullable=False)  # by average traded value, 1 = most traded
    traded_value = Column(Float)  # average daily traded value of the last 3 months, in the currency below
    currency = Column(String)  # currency of the listing
    total_return = Column(Float)
    pa_return = Column(Float)
    return_1y = Column(Float)
    return_3y = Column(Float)
    return_5y = Column(Float)
    volatility = Column(Float)
    sharpe_ratio = Column(Float)
    sortino_ratio = Column(Float)
    best_month = Column(Float)
    worst_month = Column(Float)
    max_drawdown = Column(Float)
    skewness = Column(Float)
    built_at = Column(DateTime, nullable=False)


class EtfClass(Base):
    """Asset class of each ETF of the catalog (one row per ISIN: every line of a fund shares it), with the Degiro data
    it comes from: Degiro's asset allocation if usable, otherwise rules on the ETP type and the name (source).
    """

    __tablename__ = 'etf_classes'
    isin = Column(String, primary_key=True)
    name = Column(String)  # Degiro name of the fund
    asset_class = Column(String, nullable=False)  # Equity, Fixed Income, Money Market, Commodities, ...
    leveraged = Column(Boolean, nullable=False)  # leveraged or inverse (e.g. 3x, -1x, daily short)
    source = Column(String, nullable=False)  # degiro, etp type, name rule
    # sub-class within the class (equity segment, bond type, commodity or crypto group), region (of the equities, or
    # the market of the bonds held), where the region comes from (degiro, benchmark, name), currency hedging
    sub_class = Column(String)
    region = Column(String)
    region_source = Column(String)
    hedged = Column(Boolean)
    hedge_currency = Column(String)
    degiro_allocation = Column(String)  # Degiro's asset allocation (Shares, Bonds, ...), none if unknown
    degiro_region = Column(String)
    degiro_benchmark = Column(String)
    degiro_etp_type = Column(Integer)  # 1 ETF, 2 note (currency, leveraged), 3 ETC (commodity), 4 crypto ETP
    classified_at = Column(DateTime, nullable=False)


class YahooCurrencyFix(Base):
    """A Yahoo Finance listing whose prices are in another currency than the one Yahoo reports (e.g. USD prices labelled
    CHF on SIX), found by the mapping: its prices match those of the Degiro product only in that currency. Our
    correction, kept apart from the Yahoo data of yahoo_instruments; checked again at each mapping of the product.
    """

    __tablename__ = 'yahoo_currency_fixes'
    ticker = Column(String, primary_key=True)  # Yahoo Finance listing
    yahoo_currency = Column(String)  # as Yahoo reports it (none if Yahoo reports none)
    currency = Column(String, nullable=False)  # of the prices
    gap = Column(Float)  # median daily gap to the Degiro prices in that currency
    product_id = Column(Integer)  # Degiro product whose prices showed it
    detected_at = Column(DateTime, nullable=False)


# Yahoo Finance listing of each Degiro product (several products may share a listing)
class DegiroYahooMap(Base):
    """Search of the Yahoo Finance listing of each Degiro product: the ISIN of the product (from Degiro) when it was
    searched, the listing (none if not found), the status of the last search (found, not found, failed), the rule that
    chose the listing and when the search was made.
    """

    __tablename__ = 'degiro_yahoo_map'
    product_id = Column(Integer, primary_key=True)
    isin = Column(String)
    ticker = Column(String)
    status = Column(String, nullable=False)
    rule = Column(String)
    searched_at = Column(DateTime)


# Version of the database schema (one row), see storage/migrations.py
class SchemaVersion(Base):
    """Version of the database schema."""

    __tablename__ = 'schema_version'
    id = Column(Integer, primary_key=True)
    version = Column(Integer, nullable=False)


# Broker accounts added by the user
class BrokerAccount(Base):
    """A broker account: name (the portfolio name), broker, base currency (detected at the first connection) and
    credentials file (in the credentials folder).
    """

    __tablename__ = 'accounts'
    name = Column(String, primary_key=True)
    broker = Column(String, nullable=False)
    currency = Column(String)
    credentials_file = Column(String, nullable=False)
    position = Column(Integer, nullable=False)  # order in which the accounts were added


# When the Degiro records of each account were last downloaded (the next update downloads from shortly before)
class DegiroDownload(Base):
    """The last successful download of an account's Degiro records, and the last one over the full ten years."""

    __tablename__ = 'degiro_downloads'
    account = Column(String, primary_key=True)
    last_at = Column(DateTime, nullable=False)
    full_at = Column(DateTime)


# The countries of the holdings of the funds held (market_data.fund_countries), from their issuers or justETF
class FundCountry(Base):
    """Weight of a country in the holdings of a fund (by ISIN), as a fraction: Other is the part whose country is not
    known (the part justETF does not give by country).
    """

    __tablename__ = 'fund_countries'
    isin = Column(String, primary_key=True)
    country = Column(String, primary_key=True)
    weight = Column(Float, nullable=False)


class FundCountriesFetch(Base):
    """When the countries of a fund were last fetched, whether they were found, where (the issuer, or justETF), and
    the date of the holdings they are computed from (None if not given).
    """

    __tablename__ = 'fund_countries_fetches'
    isin = Column(String, primary_key=True)
    fetched_at = Column(DateTime, nullable=False)
    found = Column(Boolean, nullable=False)
    holdings_date = Column(Date)
    source = Column(String)


# The currency pairs the last update of each account computed its exchange rates from (its next update downloads them)
class FxPairsRead(Base):
    """The currency pairs read by the last successful update of an account (e.g. EUR/CHF, USD/CHF; none if it converted
    nothing), comma-separated.
    """

    __tablename__ = 'fx_pairs_read'
    account = Column(String, primary_key=True)
    pairs = Column(String, nullable=False)
    saved_at = Column(DateTime, nullable=False)


# Currency pairs traded at Degiro, with the product of their exchange rate (from the account information)
class CurrencyPair(Base):
    """A currency pair, e.g. EUR/CHF: the price of one EUR in CHF is the price of the product."""

    __tablename__ = 'currency_pairs'
    pair = Column(String, primary_key=True)  # {base}/{quote}
    base = Column(String, nullable=False)
    quote = Column(String, nullable=False)
    product_id = Column(Integer, nullable=False)


# Settings of each account chosen by the user
class AccountSetting(Base):
    """Settings of an account."""

    __tablename__ = 'account_settings'
    account = Column(String, primary_key=True)
    benchmark_rebalancing_freq = Column(String, nullable=False)


# Instruments of the benchmark of each account, with their weights
class BenchmarkComponent(Base):
    """One instrument of the benchmark of an account."""

    __tablename__ = 'benchmark_components'
    account = Column(String, primary_key=True)
    label = Column(String, primary_key=True)
    search = Column(String, nullable=False)  # ISIN or Yahoo Finance ticker searched for its prices
    ticker = Column(String)  # Yahoo Finance listing found by the search (searched again if missing)
    weight = Column(Float, nullable=False)
    position = Column(Integer, nullable=False)  # display order


# Strategic asset allocations of each account (see config.allocations), saved under a name
class SaaAllocation(Base):
    """A strategic asset allocation of an account: weight mode, rebalancing and optimization settings (JSON)."""

    __tablename__ = 'saa_allocations'
    account = Column(String, primary_key=True)
    name = Column(String, primary_key=True)
    weight_mode = Column(String, nullable=False)  # manual or optimize
    rebalancing_freq = Column(String, nullable=False)
    settings = Column(String, nullable=False)  # OptimizationSettings as JSON
    saved_at = Column(DateTime, nullable=False)
    txn_cost_prop = Column(Float)  # transaction costs of the backtest: fraction of each trade (None: the default)
    txn_cost_fixed = Column(Float)  # and fixed amount per instrument traded, in the account currency
    txn_cost_max = Column(Float)  # cap of the costs of each instrument traded (None: no cap)
    initial_capital = Column(Float)  # the cash the backtest starts with, in the account currency (None: the default)


class SaaClass(Base):
    """The target weight of an asset class in an allocation, and how the class is split (none, region, sub_class)."""

    __tablename__ = 'saa_classes'
    account = Column(String, primary_key=True)
    allocation = Column(String, primary_key=True)
    asset_class = Column(String, primary_key=True)
    weight = Column(Float, nullable=False)  # fraction of the portfolio
    split = Column(String)
    position = Column(Integer, nullable=False)  # display order


class SaaBucket(Base):
    """A part of a split asset class in an allocation (a region or a sub-class) and its weight in the class."""

    __tablename__ = 'saa_buckets'
    account = Column(String, primary_key=True)
    allocation = Column(String, primary_key=True)
    asset_class = Column(String, primary_key=True)
    value = Column(String, primary_key=True)
    weight = Column(Float, nullable=False)  # fraction of the class
    position = Column(Integer, nullable=False)


class SaaInstrument(Base):
    """An instrument chosen for a bucket of an allocation, with its weight in the bucket."""

    __tablename__ = 'saa_instruments'
    account = Column(String, primary_key=True)
    allocation = Column(String, primary_key=True)
    ticker = Column(String, primary_key=True)  # Yahoo Finance listing
    isin = Column(String)  # Degiro ISIN of the fund
    asset_class = Column(String, nullable=False)
    bucket = Column(String)  # value of the bucket (None: the class is not split)
    weight = Column(Float, nullable=False)  # fraction of the bucket
    position = Column(Integer, nullable=False)


# Interactive Brokers: the Flex reports downloaded (brokers/ibkr), as IBKR sent them
class IbkrFlexReport(Base):
    """An Activity Flex Query report of an account, for a period (the XML of IBKR, read by the IBKR ledger)."""

    __tablename__ = 'ibkr_flex_reports'
    account = Column(String, primary_key=True)
    from_date = Column(Date, primary_key=True)
    to_date = Column(Date, primary_key=True)
    downloaded_at = Column(DateTime, nullable=False)
    xml = Column(Text, nullable=False)


# Price alerts (see alerts/): the listings watched, the alerts found and the switch of the monitor
class WatchlistEntry(Base):
    """A listing whose price is watched for new highs and lows, in a currency (e.g. the base currency of a portfolio
    holding it): a listing may be watched in several.
    """

    __tablename__ = 'watchlist'
    ticker = Column(String, primary_key=True)  # Yahoo Finance listing
    currency = Column(String, primary_key=True)  # of the prices compared
    added_at = Column(DateTime, nullable=False)


class PriceAlert(Base):
    """A price of a day at or beyond the lowest or highest close of a window before the day (the longest window
    reached that day), and when it was sent.
    """

    __tablename__ = 'price_alerts'
    ticker = Column(String, primary_key=True)
    currency = Column(String, primary_key=True)  # of the price and the extreme (see WatchlistEntry)
    day = Column(Date, primary_key=True)
    kind = Column(String, primary_key=True)  # low or high
    window_months = Column(Integer, nullable=False)
    price = Column(Float, nullable=False)
    price_at = Column(DateTime, nullable=False)  # time of the price (market time zone, without zone)
    extreme = Column(Float, nullable=False)  # lowest or highest close of the window
    extreme_day = Column(Date, nullable=False)
    detected_at = Column(DateTime, nullable=False)
    sent_at = Column(DateTime)  # None: not sent yet
    listing_price = Column(Float)  # the price in the listing's currency, if it is another one
    listing_currency = Column(String)


class AlertSetting(Base):
    """The switch of the price alert monitor (one row)."""

    __tablename__ = 'alert_settings'
    id = Column(Integer, primary_key=True)
    monitor_on = Column(Boolean, nullable=False)


class AlertMonitorStatus(Base):
    """What the price alert monitor (its own process, see alerts/monitor.py) did last (one row), for the Alerts page."""

    __tablename__ = 'alert_monitor_status'
    id = Column(Integer, primary_key=True)
    seen_at = Column(DateTime, nullable=False)  # end of its last pass (market time, without zone): it is running
    keeping_awake = Column(Boolean, nullable=False)
    last_poll = Column(DateTime)
    prices = Column(Integer, nullable=False)  # prices of today received at the last poll
    stale = Column(String, nullable=False)  # listings not checked at the last poll (closes not up to date), comma list
    last_error = Column(String)  # of the last poll or sending (None: they succeeded)


def init_db():
    """Create the database file, its missing tables and indexes, upgrade an older schema and add the default settings
    of new accounts (called once at start-up).
    """
    from portfolio_manager.storage.migrations import seed_default_settings, upgrade_schema

    os.makedirs(DATA_DIR, exist_ok=True)
    new_database = not inspect(engine).get_table_names()
    Base.metadata.create_all(engine)
    # create_all does not add new indexes to existing tables
    for table in Base.metadata.sorted_tables:
        for index in table.indexes:
            index.create(engine, checkfirst=True)
    upgrade_schema(engine, new_database=new_database)
    seed_default_settings()
