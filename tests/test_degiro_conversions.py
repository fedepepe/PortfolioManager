import logging

import pandas as pd

from portfolio_manager.brokers.degiro.conversions import cash_conversions
from portfolio_manager.brokers.degiro.ledger import trade_roundings

T = pd.Timestamp


def conversion_lines(rows: list[tuple]) -> pd.DataFrame:
    # conversions: (time, foreign amount sold, currency, base amount received); two lines each, as on the statement
    lines = []
    for when, sold, currency, received in rows:
        lines += [(when, -sold, currency), (when, received, 'CHF')]
    return pd.DataFrame(lines, columns=['date', 'change', 'currency']).set_index('date')


NO_TRADES = pd.DataFrame({'total': []}, index=pd.DatetimeIndex([]))


def test_dividend_conversions_kept_with_both_lines():
    lines = conversion_lines(
        [(T('2024-06-28 05:58'), 13.83, 'USD', 12.40), (T('2024-06-29 04:51'), 32.36, 'USD', 29.01)]
    )
    conversions, of_trades = cash_conversions(lines, NO_TRADES, 'CHF')
    assert of_trades.empty
    assert conversions['change'].tolist() == [-13.83, 12.40, -32.36, 29.01]
    assert conversions['currency'].tolist() == ['USD', 'CHF', 'USD', 'CHF']


def test_conversion_of_a_sale_left_out_a_purchase_for_a_fee_kept():
    # selling a USD listing: its dollars are converted too, for the amount of the trade (in the trade already)
    trades = pd.DataFrame({'total': [3389.80]}, index=[T('2024-02-22 10:00')])
    lines = conversion_lines(
        [(T('2024-02-22 15:00'), 3389.80, 'USD', 2984.82), (T('2024-02-24 05:00'), 32.75, 'USD', 28.78)]
    )
    conversions, of_trades = cash_conversions(lines, trades, 'CHF')
    assert conversions['change'].tolist() == [-32.75, 28.78]  # the dividend's
    assert of_trades['change'].tolist() == [-3389.80] and of_trades['currency'].tolist() == [
        'USD'
    ]  # the trade's: foreign leg
    # euros bought to pay a fee in euros: the francs out, the euros in
    fee = conversion_lines([(T('2024-02-06 05:00'), -2.50, 'EUR', -2.34)])
    assert cash_conversions(fee, NO_TRADES, 'CHF')[0]['change'].tolist() == [2.50, -2.34]


def test_two_currencies_converted_at_the_same_time():
    # as on 27 Sep 2024: EUR and USD dividends converted in the same instant, each pair of lines consecutive
    lines = pd.DataFrame(
        {
            'id': [1, 2, 5, 6],
            'change': [-85.10, 80.29, -45.12, 38.09],
            'currency': ['EUR', 'CHF', 'USD', 'CHF'],
        },
        index=[T('2024-09-27 05:50')] * 4,
    )
    assert cash_conversions(lines, NO_TRADES, 'CHF')[0]['change'].tolist() == [-85.10, 80.29, -45.12, 38.09]
    # the dollars' conversion matches a trade: only the euros' kept
    trades = pd.DataFrame({'total': [-45.12]}, index=[T('2024-09-26 15:00')])
    assert cash_conversions(lines, trades, 'CHF')[0]['currency'].tolist() == ['EUR', 'CHF']


def test_conversion_lines_not_understood_are_reported(caplog):
    # two foreign currencies at the same time without the base-line pairs
    lines = pd.DataFrame(
        {'id': [1, 2, 3], 'change': [-10.0, 9.0, 1.0], 'currency': ['EUR', 'USD', 'GBP']}, index=[T('2024-01-02')] * 3
    )
    with caplog.at_level(logging.WARNING):
        assert all(lines.empty for lines in cash_conversions(lines, NO_TRADES, 'CHF'))
    assert 'not understood' in caplog.text


def test_trade_lines_have_a_quantity():
    # a bond's accrued interest bought or sold with it ('Acquisto Cedola') is a coupon, not a trade's line
    import re

    from portfolio_manager.brokers.degiro.ledger import TRADE_PATTERN

    assert re.search(TRADE_PATTERN, 'Acquisto 4’000 ITALIEN 19/49@91.75 EUR (IT0005363111)')
    assert re.search(TRADE_PATTERN, 'Vendita 69 Xtrackers MSCI World Information Technology UCITS 1C ETF@93')
    assert not re.search(TRADE_PATTERN, 'Acquisto Cedola')
    assert not re.search(TRADE_PATTERN, 'CAMBIO DI PRODOTTO: Vendita 36 Some ETF@171 EUR (XX0000000002)')


def test_trade_roundings():
    # a trade's foreign line and its conversion's foreign leg net out, but for Degiro's rounding
    when = T('2025-02-27 13:54:18')
    lines = pd.DataFrame(
        {
            'value_date': when,
            'currency': ['USD', 'USD', 'USD', 'USD'],
            'change': [-3297.00, 3297.01, -3279.87, 3279.87],
        },
        index=[when, when, T('2025-02-27 08:00:01'), T('2025-02-27 08:00:01')],
    )
    roundings = trade_roundings(lines)
    assert roundings.index.tolist() == [when]
    assert roundings['change'].tolist() == [0.01] and roundings['currency'].tolist() == ['USD']
