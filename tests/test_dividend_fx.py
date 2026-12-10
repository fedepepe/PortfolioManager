import pandas as pd
import pytest

from portfolio_manager.backtest.workflows import _dividends_to_base_currency
from portfolio_manager.brokers.degiro.dividend_fx import dividend_conversions, realized_rates

T = pd.Timestamp


def statement(rows: list[tuple]) -> pd.DataFrame:
    # statement lines: (time, change, currency, product id, value date)
    df = pd.DataFrame(rows, columns=['date', 'change', 'currency', 'product_id', 'value_date']).set_index('date')
    df['value_date'] = pd.to_datetime(df['value_date'])
    return df


def conversion_lines(rows: list[tuple]) -> pd.DataFrame:
    # conversions: (time, foreign amount sold, currency, base amount received); two lines each, as on the statement
    lines = []
    for when, sold, currency, received in rows:
        lines += [(when, -sold, currency), (when, received, 'CHF')]
    return pd.DataFrame(lines, columns=['date', 'change', 'currency']).set_index('date')


NO_TRADES = pd.DataFrame({'total': []}, index=pd.DatetimeIndex([]))


def test_each_dividend_at_the_rate_of_the_conversion_that_follows_it():
    dividends = statement(
        [
            (T('2024-06-27 05:40'), 13.83, 'USD', 1, '2024-06-26'),
            (T('2024-06-28 05:31'), 32.36, 'USD', 2, '2024-06-27'),
        ]
    )
    conversions = dividend_conversions(
        conversion_lines([(T('2024-06-28 05:58'), 13.83, 'USD', 12.40), (T('2024-06-29 04:51'), 32.36, 'USD', 29.01)]),
        NO_TRADES,
        'CHF',
    )
    rates = realized_rates(dividends, conversions, pd.Series([0.9, 0.9]))
    assert rates.tolist() == pytest.approx([12.40 / 13.83, 29.01 / 32.36])  # the francs actually credited


def test_dividends_converted_together_share_the_rate():
    dividends = statement(
        [(T('2024-05-01 05:00'), 16.96, 'USD', 1, '2024-04-30'), (T('2024-05-01 05:10'), 27.24, 'USD', 2, '2024-04-30')]
    )
    conversions = dividend_conversions(
        conversion_lines([(T('2024-05-01 06:00'), 44.20, 'USD', 40.54)]), NO_TRADES, 'CHF'
    )
    rates = realized_rates(dividends, conversions, pd.Series([0.9, 0.9]))
    assert rates.tolist() == pytest.approx([40.54 / 44.20] * 2)


def test_conversion_of_a_sale_left_out():
    # selling a USD listing: its dollars are converted too, for the amount of the trade
    trades = pd.DataFrame({'total': [3389.80]}, index=[T('2024-02-22 10:00')])
    lines = conversion_lines(
        [(T('2024-02-22 15:00'), 3389.80, 'USD', 2984.82), (T('2024-02-24 05:00'), 32.75, 'USD', 28.78)]
    )
    conversions = dividend_conversions(lines, trades, 'CHF')
    assert conversions['sold'].tolist() == [32.75]  # only the dividend's
    # a purchase of foreign currency (e.g. to pay a fee in EUR) is not a conversion into the base currency either
    fee = conversion_lines([(T('2024-02-06 05:00'), -2.50, 'EUR', -2.34)])
    assert dividend_conversions(fee, NO_TRADES, 'CHF').empty


def test_dividend_not_converted_yet_keeps_the_market_rate():
    dividends = statement(
        [(T('2026-12-01 05:00'), 30.0, 'USD', 1, '2026-11-30'), (T('2026-12-03 05:00'), 20.0, 'USD', 2, '2026-12-02')]
    )
    # one conversion, before the second dividend was booked: it takes the first one only
    conversions = dividend_conversions(
        conversion_lines([(T('2026-12-02 05:00'), 30.0, 'USD', 26.70)]), NO_TRADES, 'CHF'
    )
    rates = realized_rates(dividends, conversions, pd.Series([0.9, 0.88]))
    assert rates.tolist() == pytest.approx([26.70 / 30.0, 0.88])


def test_coupon_and_its_tax_converted_together():
    dividends = statement(
        [(T('2025-03-01 05:00'), 100.0, 'EUR', 7, '2025-02-28'), (T('2025-03-01 05:00'), -26.0, 'EUR', 7, '2025-02-28')]
    )
    conversions = dividend_conversions(
        conversion_lines([(T('2025-03-02 05:00'), 74.0, 'EUR', 69.56)]), NO_TRADES, 'CHF'
    )
    rates = realized_rates(dividends, conversions, pd.Series([0.95, 0.95]))
    assert rates.tolist() == pytest.approx([69.56 / 74.0] * 2)  # the net amount converted, both lines at its rate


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
    conversions = dividend_conversions(lines, NO_TRADES, 'CHF')
    assert conversions[['currency', 'sold', 'received']].values.tolist() == [
        ['EUR', 85.10, 80.29],
        ['USD', 45.12, 38.09],
    ]
    # a purchase of euros (for a fee) together with a conversion of dollars: only the dollars' conversion
    mixed = lines.assign(change=[16.39, -15.00, -57.68, 44.58])
    assert dividend_conversions(mixed, NO_TRADES, 'CHF')[['currency', 'sold']].values.tolist() == [['USD', 57.68]]


def test_dividends_in_the_base_currency_with_the_conversions():
    dividends = statement(
        [(T('2024-06-27 05:40'), 13.83, 'USD', 1, '2024-06-26'), (T('2024-06-27 06:00'), 50.0, 'CHF', 3, '2024-06-26')]
    )
    dividends['Date'] = [T('2024-06-26'), T('2024-06-26')]
    fx_rates = pd.DataFrame({'USD/CHF': [0.90], 'CHF/CHF': [1.0]}, index=[T('2024-06-26')])
    conversions = dividend_conversions(
        conversion_lines([(T('2024-06-28 05:58'), 13.83, 'USD', 12.40)]), NO_TRADES, 'CHF'
    )
    result = _dividends_to_base_currency(dividends.copy(), fx_rates, 'CHF', conversions)
    assert result['amount_base_currency'].tolist() == pytest.approx([12.40, 50.0])
    market = _dividends_to_base_currency(dividends.copy(), fx_rates, 'CHF')  # without conversions: market rates
    assert market['amount_base_currency'].tolist() == pytest.approx([13.83 * 0.90, 50.0])
