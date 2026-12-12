"""The currency conversions of a Degiro statement that are not part of a trade.

Degiro converts automatically between the base currency of the account and the foreign ones: a foreign dividend a day
or two after it is credited, the euros of a fee in euros when it is paid, the cash of a trade on a foreign listing at
once. A conversion is two statement lines at the same time (FX_PATTERN of the ledger): the currency sold out, the one
bought in. The conversions of a trade are recognized by their foreign amount, equal to the amount of a trade in the days
around it: the trades settle in the base currency already (their amounts in the base currency), so only the foreign
leg of such a conversion is kept, to go with the trade's foreign line on the statement; the two cancel out but for
Degiro's rounding (e.g. a trade of 3297.005 USD: -3297.00 for the trade, +3297.01 from the conversion).
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

TRADE_MATCH_DAYS = 5  # a trade's conversion is booked within these days of the trade
AMOUNT_TOLERANCE = 0.01  # foreign amount of a trade's conversion vs the trade's amount


def is_trade_conversion(when: pd.Timestamp, amount: float, trades: pd.DataFrame) -> bool:
    """True if a conversion of a foreign amount matches the amount of a trade in the days around it."""
    if trades.empty:
        return False
    days = (pd.DatetimeIndex(trades.index) - when).days
    near = (days >= -TRADE_MATCH_DAYS) & (days <= 1)
    return bool(np.isclose(trades.loc[near, 'total'].abs(), amount, atol=AMOUNT_TOLERANCE).any())


def conversion_groups(lines: pd.DataFrame, base: str) -> list[pd.DataFrame]:
    """The conversions among the statement lines of one time, each as its lines. The two lines of a conversion are
    consecutive (by id); several conversions may share their time (e.g. EUR and USD converted together): the lines are
    taken two by two, each pair a base line and a foreign line, or all together when they do not pair up that way (a
    single foreign currency); none when they do not form conversions with the base currency.
    """
    ordered = lines.sort_values('id', kind='stable') if 'id' in lines else lines
    pairs = [ordered.iloc[i : i + 2] for i in range(0, len(ordered), 2)]
    if all(len(pair) == 2 and (pair['currency'] == base).sum() == 1 for pair in pairs):
        return pairs
    if ordered.loc[ordered['currency'] != base, 'currency'].nunique() != 1:
        return []
    return [ordered]


def cash_conversions(fx_lines: pd.DataFrame, trades: pd.DataFrame, base: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The statement lines of the conversions that are not part of a trade, in both directions (e.g. a dividend sold
    for the base currency, euros bought for a fee), and the foreign lines of the conversions of the trades. fx_lines:
    the statement's conversion lines (by time: change, currency, id); trades: the transactions (by time: total, in the
    currency of the product).
    """
    kept, of_trades = [], []
    for when, lines in fx_lines.groupby(level=0):  # the lines of a conversion share their time
        groups = conversion_groups(lines, base)
        if not groups:  # left out of the cash: its balances would drift from Degiro's
            logger.warning('Conversion lines of %s not understood, left out: %s', when, lines[['currency', 'change']])
        for conversion in groups:
            foreign = conversion.loc[conversion['currency'] != base, :]
            if is_trade_conversion(when, abs(foreign['change'].sum()), trades):
                of_trades.append(foreign)
            else:
                kept.append(conversion)
    return tuple(pd.concat(lines) if lines else fx_lines.iloc[:0] for lines in (kept, of_trades))
