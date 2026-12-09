"""Foreign dividends at the rate Degiro converted them into the base currency of the account.

A dividend (or coupon) paid in another currency is credited in that currency; Degiro converts it a day or two later
(automatic currency conversion: two statement lines at the same time, the foreign amount out and the base amount in),
at its rate, which includes its conversion cost. Converting the dividend at the market rate of its value date would
leave out that cost and the change of the rate until the conversion.

Each conversion of a foreign currency into the base currency that is not part of a trade takes, in time order, the
dividends of that currency booked before it and not converted yet (a dividend and its tax, on the same value date and
product, together); a dividend converted in several conversions gets their average rate. The part of a dividend not
converted yet keeps the market rate. Conversions of a trade (selling a foreign listing) are recognized by their foreign
amount, equal to the amount of a trade in the days around it, and left out: the trades are in the base currency
already.
"""

import numpy as np
import pandas as pd

TRADE_MATCH_DAYS = 5  # a trade's conversion is booked within these days of the trade
AMOUNT_TOLERANCE = 0.01  # foreign amount of a trade's conversion vs the trade's amount


def is_trade_conversion(when: pd.Timestamp, amount: float, trades: pd.DataFrame) -> bool:
    """True if a conversion of a foreign amount matches the amount of a trade in the days around it."""
    if trades.empty:
        return False
    days = (pd.DatetimeIndex(trades.index) - when).days
    near = (days >= -TRADE_MATCH_DAYS) & (days <= 1)
    return bool(np.isclose(trades.loc[near, 'total'].abs(), amount, atol=AMOUNT_TOLERANCE).any())


def conversion_legs(lines: pd.DataFrame, base: str) -> list[tuple[str, float, float]]:
    """The conversions among the statement lines of one time: (foreign currency, foreign change, base change) each.
    The two lines of a conversion are consecutive (by id); several conversions may share their time (e.g. EUR and USD
    converted together): the lines are taken two by two, or all together when they do not pair up (one currency).
    """
    ordered = lines.sort_values('id', kind='stable') if 'id' in lines else lines
    currencies, changes = ordered['currency'].to_list(), ordered['change'].to_list()
    pairs = [(currencies[i : i + 2], changes[i : i + 2]) for i in range(0, len(ordered) - 1, 2)]
    if len(ordered) % 2 == 0 and all(c.count(base) == 1 for c, _ in pairs):
        return [(c[1 - c.index(base)], v[1 - c.index(base)], v[c.index(base)]) for c, v in pairs]
    foreign = ordered[ordered['currency'] != base]
    if foreign['currency'].nunique() != 1:
        return []
    received = ordered.loc[ordered['currency'] == base, 'change'].sum()
    return [(foreign['currency'].iloc[0], foreign['change'].sum(), received)]


def dividend_conversions(fx_lines: pd.DataFrame, trades: pd.DataFrame, base: str) -> pd.DataFrame:
    """The conversions of foreign cash into the base currency that are not part of a trade: time, currency, foreign
    amount sold (positive) and base amount received, in time order. fx_lines: the statement's conversion lines (by
    time: change, currency, id); trades: the transactions (by time: total, in the currency of the product).
    """
    rows = []
    for when, lines in fx_lines.groupby(level=0):  # the lines of a conversion share their time
        for currency, foreign_change, received in conversion_legs(lines, base):
            sold = -foreign_change
            if sold <= 0 or received <= 0 or is_trade_conversion(when, sold, trades):
                continue  # buying foreign currency (e.g. to pay a fee), or the conversion of a trade
            rows.append({'when': when, 'currency': currency, 'sold': sold, 'received': received})
    return pd.DataFrame(rows, columns=['when', 'currency', 'sold', 'received'])


def realized_rates(dividends: pd.DataFrame, conversions: pd.DataFrame, market_rates: pd.Series) -> pd.Series:
    """Rate of each dividend line into the base currency (by position): the rates of the conversions that took it (see
    the module), the market rate for the part not converted yet. dividends: statement lines (by time: change,
    currency, product_id, value_date); market_rates: the market rate of each line (same positions).
    """
    lines = dividends.reset_index(drop=True)
    market = pd.Series(np.asarray(market_rates, dtype=float), index=lines.index)
    times = pd.Series(pd.DatetimeIndex(dividends.index), index=lines.index)
    rates = market.copy()
    keys = ['currency', 'product_id', 'value_date']
    for currency, in_currency in lines.groupby('currency'):
        groups = in_currency.groupby([in_currency[k].fillna(-1) for k in keys], sort=False)
        queue = []  # [booked at, positions, foreign amount, remaining, converted base]
        for _, group in groups:
            net = group['change'].sum()
            if net > 0:
                queue.append([times[group.index].min(), list(group.index), net, net, 0.0])
        queue.sort(key=lambda item: item[0])
        for conversion in conversions[conversions['currency'] == currency].itertuples():
            to_convert, rate = conversion.sold, conversion.received / conversion.sold
            for item in queue:
                if to_convert <= AMOUNT_TOLERANCE / 10:
                    break
                if item[0] > conversion.when or item[3] <= 0:
                    continue
                taken = min(item[3], to_convert)
                item[3] -= taken
                item[4] += taken * rate
                to_convert -= taken
        for _, positions, net, remaining, converted in queue:
            if remaining < net:  # converted at least in part
                market_rate = market[positions].mean()
                rates[positions] = (converted + remaining * market_rate) / net
    return rates
