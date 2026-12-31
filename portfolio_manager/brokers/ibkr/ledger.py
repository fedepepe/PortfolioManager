"""The ledger of an Interactive Brokers account (brokers.ledger), from its saved Activity Flex Query reports.

The reports (see brokers.ibkr.flex) hold one statement per day (Breakout by Day); a row may be in several reports
(overlapping periods): rows with a transaction id are kept once by id, the others once by content. From the sections:

- Trades (executions): the trades of instruments in their currency, the commission and taxes as fees; the currency
  conversions (asset category CASH, e.g. USD.CHF: units of USD bought against CHF) as conversion legs, the commission a
  leg too (an other account cost, as the gap of the rates to the market's).
- Cash Transactions: deposits and withdrawals; dividends, payments in lieu of dividends, withholding taxes and bond
  interest (of their instrument); interest on the cash (paid and received); other fees.
- Open Positions and Prior Period Positions: IBKR's daily closing price of each instrument held (on a trade day before
  any: the trade price).
- Conversion Rates: IBKR's daily rates of the foreign currencies to the base currency.
- Financial Instrument Information: symbol and currency of the instruments (by IBKR contract id).
- Net Asset Value in Base: IBKR's daily NAV, to check the backtest against (ibkr_nav).

The days of the ledger are the days of IBKR's NAV. Corporate actions (e.g. splits) and transfers of positions are not
translated yet: a warning names them.
"""

import logging
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime
from functools import lru_cache

import numpy as np
import pandas as pd

from portfolio_manager.brokers.base import INSTRUMENT_COLUMNS
from portfolio_manager.brokers.ibkr.flex import parse_date
from portfolio_manager.brokers.ledger import CASH_COLUMNS, TRADE_COLUMNS, AccountLedger, CashKind
from portfolio_manager.config.accounts import Account
from portfolio_manager.storage.queries import query_ibkr_flex_reports

logger = logging.getLogger(__name__)

# the kind of each type of cash transaction (IBKR's names)
CASH_TRANSACTION_KINDS = {
    'Deposits/Withdrawals': CashKind.DEPOSIT,
    'Dividends': CashKind.DIVIDEND,
    'Payment In Lieu Of Dividends': CashKind.DIVIDEND,
    'Withholding Tax': CashKind.DIVIDEND,
    'Bond Interest Received': CashKind.DIVIDEND,
    'Bond Interest Paid': CashKind.DIVIDEND,
    'Broker Interest Paid': CashKind.INTEREST,
    'Broker Interest Received': CashKind.INTEREST,
    'Other Fees': CashKind.OTHER_ACCOUNT_COST,
    'Commission Adjustments': CashKind.OTHER_ACCOUNT_COST,
}
TRADED_ASSETS = {'STK', 'ETF', 'FUND', 'BOND', 'WAR'}  # asset categories translated as instrument trades
CONVERSION_ASSET = 'CASH'  # currency conversions (forex trades)
# rows of a report that sum others up (e.g. one order of several executions): left out
SUMMARY_LEVELS = {'SUMMARY', 'ORDER', 'CLOSED_LOT', 'SYMBOL_SUMMARY', 'ASSET_SUMMARY'}


def report_rows(xmls: list[str]) -> dict[str, list[dict]]:
    """The rows of every report by tag (attributes as text), each kept once (see the module); parsed once while the
    reports stay the same (the same rows returned: to be read only).
    """
    return _parsed_rows(tuple(xmls))


@lru_cache(maxsize=4)
def _parsed_rows(xmls: tuple[str, ...]) -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = defaultdict(list)
    seen: set[tuple] = set()
    for xml in xmls:
        for statement in ET.fromstring(xml).iter('FlexStatement'):
            for section in statement:
                for row in section:
                    attributes = dict(row.attrib)
                    transaction = attributes.get('transactionID')
                    key = (row.tag, transaction) if transaction else (row.tag, *sorted(attributes.items()))
                    if key in seen:
                        continue
                    seen.add(key)
                    rows[row.tag].append(attributes)
    return rows


def parse_time(text: str | None) -> pd.Timestamp:
    """A date and time of a report (e.g. 20261211;093015), NaT if missing."""
    if not text:
        return pd.NaT
    parts = re.split(r'[;, ]', text.strip(), maxsplit=1)
    day = parse_date(parts[0])
    if day is None:
        return pd.NaT
    if len(parts) == 2 and re.fullmatch(r'\d{6}', parts[1]):
        clock = datetime.strptime(parts[1], '%H%M%S').time()
        return pd.Timestamp(datetime.combine(day, clock))
    return pd.Timestamp(day)


def day_of(text: str | None) -> pd.Timestamp:
    """The day (without time) of a date of a report, NaT if missing."""
    day = parse_date(text)
    return pd.Timestamp(day) if day is not None else pd.NaT


def number(text: str | None) -> float:
    """A number of a report (0 if empty)."""
    return float(text) if text not in (None, '') else 0.0


def detailed(rows: list[dict]) -> list[dict]:
    """The rows of the details (not of the summaries)."""
    return [r for r in rows if r.get('levelOfDetail', '').upper() not in SUMMARY_LEVELS]


def nav_days(rows: dict[str, list[dict]]) -> pd.DatetimeIndex:
    """The days of IBKR's NAV (the days of the reports, if none)."""
    days = {day_of(r.get('reportDate')) for r in rows['EquitySummaryByReportDateInBase']}
    if not days:
        days = {day_of(r.get('reportDate')) for r in rows['ConversionRate']}
    return pd.DatetimeIndex(sorted(d for d in days if not pd.isna(d)))


def fx_rates(rows: dict[str, list[dict]], base: str, days: pd.DatetimeIndex) -> pd.DataFrame:
    """IBKR's daily rates of the currencies to the base ({currency}/{base}; the base: ones), on the days."""
    records = [
        (day_of(r['reportDate']), f'{r["fromCurrency"]}/{base}', number(r['rate']))
        for r in rows['ConversionRate']
        if r.get('toCurrency') == base and r.get('fromCurrency') not in (None, '', base)
    ]
    rates = pd.DataFrame(records, columns=['day', 'pair', 'rate'])
    table = rates.pivot_table(index='day', columns='pair', values='rate', aggfunc='last') if records else None
    table = table if table is not None else pd.DataFrame(index=days)
    table = table.reindex(table.index.union(days)).sort_index().ffill().reindex(days)
    table[f'{base}/{base}'] = 1.0
    table.columns.name = None
    return table


def instrument_trades(rows: list[dict], rates: pd.DataFrame, base: str) -> pd.DataFrame:
    """The executions of instruments as ledger trades, by time: the fees (commission and taxes) in the currency of the
    trade (a commission in another currency converted at the market rates of the day).
    """
    records, times = [], []
    for r in detailed(rows):
        if r.get('assetCategory') not in TRADED_ASSETS:
            continue
        day = day_of(r.get('tradeDate')) if r.get('tradeDate') else parse_time(r.get('dateTime')).normalize()
        currency = r['currency']
        commission, commission_currency = number(r.get('ibCommission')), r.get('ibCommissionCurrency') or currency
        if commission_currency != currency and commission:
            commission *= _rate(rates, day, commission_currency, base) / _rate(rates, day, currency, base)
        records.append(
            {
                'day': day,
                'instrument': int(r['conid']),
                'units': number(r['quantity']),
                'currency': currency,
                'amount': number(r['proceeds']),
                'fees': commission + number(r.get('taxes')),
                'amount_base': np.nan,  # at the market rate of the day
                'fees_base': np.nan,
            }
        )
        times.append(parse_time(r.get('dateTime')) if r.get('dateTime') else day)
    trades = pd.DataFrame(records, columns=TRADE_COLUMNS, index=pd.DatetimeIndex(times))
    return trades.sort_index(kind='stable')


def _rate(rates: pd.DataFrame, day: pd.Timestamp, currency: str, base: str) -> float:
    """The market rate of a currency to the base on a day (the last one before, if the day has none)."""
    column = rates[f'{currency}/{base}'].dropna()
    return float(column[column.index <= day].iloc[-1]) if (column.index <= day).any() else float(column.iloc[0])


def conversions(rows: list[dict]) -> pd.DataFrame:
    """The currency conversions as cash events, by time: the currency bought, the currency sold and the commission
    (each a leg; their value at the market rate, summed, is the cost of the conversion).
    """
    records, times = [], []
    for r in detailed(rows):
        if r.get('assetCategory') != CONVERSION_ASSET:
            continue
        bought, sold = r['symbol'].split('.')  # e.g. USD.CHF: quantity in USD, proceeds in CHF
        when = parse_time(r.get('dateTime'))
        legs = [(bought, number(r['quantity'])), (sold, number(r['proceeds']))]
        if number(r.get('ibCommission')):
            legs.append((r.get('ibCommissionCurrency') or sold, number(r['ibCommission'])))
        for currency, amount in legs:
            records.append(_cash_event(CashKind.CONVERSION, when, np.nan, currency, amount))
            times.append(when)
    return pd.DataFrame(records, columns=CASH_COLUMNS, index=pd.DatetimeIndex(times))


def _cash_event(kind: CashKind, value_date: pd.Timestamp, instrument, currency: str, amount: float) -> dict:
    return {
        'kind': kind,
        'value_date': value_date,
        'instrument': instrument,
        'currency': currency,
        'amount': amount,
        'amount_base': np.nan,  # at the market rate of its day
    }


def cash_transactions(rows: list[dict], account_name: str) -> pd.DataFrame:
    """The cash transactions as cash events, by time (types without a kind: other account costs, with a warning)."""
    records, times, unknown = [], [], set()
    for r in detailed(rows):
        kind = CASH_TRANSACTION_KINDS.get(r.get('type', ''))
        if kind is None:
            unknown.add(r.get('type', ''))
            kind = CashKind.OTHER_ACCOUNT_COST
        when = parse_time(r.get('dateTime')) if r.get('dateTime') else day_of(r.get('reportDate'))
        instrument = int(r['conid']) if kind == CashKind.DIVIDEND and r.get('conid') else np.nan
        records.append(_cash_event(kind, when, instrument, r['currency'], number(r['amount'])))
        times.append(when)
    if unknown:
        logger.warning(
            '%s: IBKR cash transactions of unknown types, counted as other account costs: %s',
            account_name,
            ', '.join(sorted(unknown)),
        )
    return pd.DataFrame(records, columns=CASH_COLUMNS, index=pd.DatetimeIndex(times))


def instruments(rows: dict[str, list[dict]], trades: pd.DataFrame) -> pd.DataFrame:
    """Symbol (the name, if none) and currency of each instrument traded, by contract id, in the order of the first
    trades.
    """
    details = instrument_details(rows).reindex(list(dict.fromkeys(trades['instrument'])))
    details['symbol'] = details['symbol'].fillna(details['name'])
    return details[['symbol', 'currency']]


def prices(rows: dict[str, list[dict]], trades: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """IBKR's closing price of each instrument on the days it was held (Open Positions, Prior Period Positions), the
    trade price on a trade day without one; by day and contract id.
    """
    records = [
        (day_of(r.get('reportDate')), int(r['conid']), number(r['markPrice']))
        for r in rows['OpenPosition']
        if r.get('conid') and r.get('markPrice') and r.get('levelOfDetail', 'SUMMARY').upper() != 'LOT'
    ]
    records += [
        (day_of(r.get('date') or r.get('reportDate')), int(r['conid']), number(r['price']))
        for r in rows['PriorPeriodPosition']
        if r.get('conid') and r.get('price')
    ]
    table = pd.DataFrame(records, columns=['day', 'instrument', 'price'])
    table = table.pivot_table(index='day', columns='instrument', values='price', aggfunc='last')
    table = table.reindex(index=days, columns=list(dict.fromkeys(trades['instrument'])))
    for r in detailed(rows['Trade']):  # a trade day without IBKR's price: the trade price
        if r.get('assetCategory') in TRADED_ASSETS:
            day, instrument = day_of(r.get('tradeDate')), int(r['conid'])
            if day in table.index and pd.isna(table.loc[day, instrument]):
                table.loc[day, instrument] = number(r['tradePrice'])
    table.columns.name = None
    return table


def warn_untranslated(rows: dict[str, list[dict]], account_name: str):
    """Warn about the rows the ledger does not translate yet (corporate actions, transfers of positions, other
    assets).
    """
    actions = sorted({r.get('type') or r.get('actionDescription', '') for r in rows['CorporateAction']})
    if actions:
        logger.warning('%s: IBKR corporate actions not translated yet: %s', account_name, ', '.join(actions))
    transfers = [r for r in rows['Transfer'] if r.get('assetCategory') in TRADED_ASSETS]
    if transfers:
        logger.warning('%s: %d IBKR transfers of positions not translated yet', account_name, len(transfers))
    others = sorted({r.get('assetCategory', '') for r in rows['Trade']} - TRADED_ASSETS - {CONVERSION_ASSET})
    if others:
        logger.warning('%s: IBKR trades of assets not translated yet: %s', account_name, ', '.join(others))


def ibkr_ledger(account: Account) -> AccountLedger:
    """The ledger of an IBKR account from its saved reports (no download)."""
    rows = report_rows(query_ibkr_flex_reports(account.name))
    warn_untranslated(rows, account.name)
    days = nav_days(rows)
    rates = fx_rates(rows, account.currency, days)
    trades = instrument_trades(rows['Trade'], rates, account.currency)
    instrument_prices = prices(rows, trades, days)
    cash = pd.concat([cash_transactions(rows['CashTransaction'], account.name), conversions(rows['Trade'])])
    return AccountLedger(
        trades=trades,
        cash=cash.sort_index(kind='stable'),
        instruments=instruments(rows, trades),
        prices=instrument_prices,
        fx_rates=rates,
        adjusted_prices=pd.DataFrame(index=days),  # none yet: the backtest uses IBKR's prices (Yahoo's: later)
        cash_currencies=None,  # the cash of every currency stays in its currency
    )


def product_type(row: dict) -> str:
    """The product type of an instrument, as Degiro's (STOCK, ETF, BOND, ...): IBKR's asset category, an ETF by its
    sub-category.
    """
    category = row.get('assetCategory', '')
    if category == 'STK' and row.get('subCategory', '').upper() == 'ETF':
        return 'ETF'
    return {'STK': 'STOCK', 'ETF': 'ETF', 'BOND': 'BOND', 'FUND': 'FUND', 'WAR': 'WARRANT'}.get(category, category)


def instrument_details(rows: dict[str, list[dict]]) -> pd.DataFrame:
    """Name, symbol, ISIN, currency and product type of every instrument of the reports, by contract id (the
    Financial Instrument Information first, then the trades and positions).
    """
    details = {}
    for tag in ('SecurityInfo', 'Trade', 'OpenPosition'):
        for r in rows[tag]:
            if r.get('conid') and r.get('assetCategory') in TRADED_ASSETS and r.get('currency'):
                details.setdefault(
                    int(r['conid']),
                    (r.get('description') or None, r.get('symbol') or None, r.get('isin') or None, r['currency'],
                     product_type(r)),
                )  # fmt: skip
    return pd.DataFrame.from_dict(details, orient='index', columns=INSTRUMENT_COLUMNS)


def ibkr_instruments(account: Account) -> pd.DataFrame:
    """The instruments traded in the account (see instrument_details), by contract id, in the order of the trades."""
    rows = report_rows(query_ibkr_flex_reports(account.name))
    traded = [int(r['conid']) for r in detailed(rows['Trade']) if r.get('assetCategory') in TRADED_ASSETS]
    return instrument_details(rows).reindex(list(dict.fromkeys(traded)))


def ibkr_nav(account: Account) -> pd.Series:
    """IBKR's daily NAV of the account in its base currency (Net Asset Value in Base), by day."""
    rows = report_rows(query_ibkr_flex_reports(account.name))
    nav = {day_of(r.get('reportDate')): number(r.get('total')) for r in rows['EquitySummaryByReportDateInBase']}
    return pd.Series(nav, dtype=float).sort_index()
