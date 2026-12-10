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

from dataclasses import dataclass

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
    converted together): the lines are taken two by two, each pair a base line and a foreign line, or all together
    when they do not pair up that way (a single foreign currency).
    """
    ordered = lines.sort_values('id', kind='stable') if 'id' in lines else lines
    pairs = [ordered.iloc[i : i + 2] for i in range(0, len(ordered), 2)]
    if all(len(pair) == 2 and (pair['currency'] == base).sum() == 1 for pair in pairs):
        legs = []
        for pair in pairs:
            base_line = pair[pair['currency'] == base].iloc[0]
            foreign_line = pair[pair['currency'] != base].iloc[0]
            legs.append((foreign_line['currency'], foreign_line['change'], base_line['change']))
        return legs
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


@dataclass
class _PendingDividend:
    """A dividend waiting for conversion: its statement lines (a dividend and its tax, netted), when it was booked,
    its foreign amount, the part not converted yet and the base amount the converted part brought.
    """

    positions: list[int]
    booked_at: pd.Timestamp
    amount: float
    remaining: float
    converted: float = 0.0

    def convert(self, available: float, rate: float) -> float:
        """Converts as much of the remaining part as available allows, at the rate; returns the amount taken."""
        taken = min(self.remaining, available)
        self.remaining -= taken
        self.converted += taken * rate
        return taken


def _pending_dividends(lines: pd.DataFrame, times: pd.Series) -> list[_PendingDividend]:
    """The dividends of one currency in the order they were booked: the lines of a product and value date netted (a
    dividend and its tax), those with a positive net amount.
    """
    keys = [lines[k].fillna(-1) for k in ['product_id', 'value_date']]
    pending = []
    for _, group in lines.groupby(keys, sort=False):
        net = group['change'].sum()
        if net > 0:
            pending.append(_PendingDividend(list(group.index), times[group.index].min(), net, net))
    return sorted(pending, key=lambda dividend: dividend.booked_at)


def realized_rates(
    dividends: pd.DataFrame, conversions: pd.DataFrame, market_rates: np.ndarray | pd.Series
) -> pd.Series:
    """Rate of each dividend line into the base currency (by position): the rates of the conversions that took it (see
    the module), the market rate for the part not converted yet. dividends: statement lines (by time: change,
    currency, product_id, value_date); market_rates: the market rate of each line (same positions).
    """
    lines = dividends.reset_index(drop=True)
    market = pd.Series(np.asarray(market_rates, dtype=float), index=lines.index)
    times = pd.Series(pd.DatetimeIndex(dividends.index), index=lines.index)
    rates = market.copy()
    for currency, in_currency in lines.groupby('currency'):
        pending = _pending_dividends(in_currency, times)
        for conversion in conversions[conversions['currency'] == currency].itertuples():
            available, rate = conversion.sold, conversion.received / conversion.sold
            for dividend in pending:  # first in, first out: the oldest dividends booked before the conversion
                if available <= AMOUNT_TOLERANCE / 10:
                    break
                if dividend.booked_at <= conversion.when and dividend.remaining > 0:
                    available -= dividend.convert(available, rate)
        for dividend in pending:
            if dividend.remaining < dividend.amount:  # converted at least in part
                market_rate = market[dividend.positions].mean()
                rates[dividend.positions] = (dividend.converted + dividend.remaining * market_rate) / dividend.amount
    return rates
