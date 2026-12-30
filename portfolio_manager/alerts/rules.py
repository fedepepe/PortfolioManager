"""The rule of the price alerts: a price at or below the lowest close, or at or above the highest close, of the last
months before its day; the closes are adjusted for distributions (alerts.currency.adjusted_closes).
"""

from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum

import pandas as pd

WINDOW_MONTHS = (12, 6, 3)  # windows of the alerts, in calendar months before the day of the price (longest first)


class AlertKind(str, Enum):
    """A new low or a new high."""

    LOW = 'low'
    HIGH = 'high'


@dataclass(frozen=True)
class Breach:
    """A price of a listing at or beyond the extreme close of a window: the longest window it reaches. Prices and
    closes are in the currency of the alert (e.g. the base currency of a portfolio); the listing's own price too when
    it is quoted in another one.
    """

    ticker: str
    kind: AlertKind
    window_months: int
    price: float
    price_at: datetime  # time of the price, in the market time zone (without zone)
    extreme: float  # the lowest (LOW) or highest (HIGH) close of the window
    extreme_day: date
    currency: str = ''  # of the price and the extreme
    listing_price: float | None = None  # the price in the listing's currency, if it is another one
    listing_currency: str = ''

    @property
    def day(self) -> date:
        """Day of the price."""
        return self.price_at.date()


def window_extremes(closes: pd.Series, day: date) -> dict[int, tuple[pd.Timestamp, pd.Timestamp]]:
    """For each window the closes cover whole (the first close on or before its start) and with closes in it, the
    days of its lowest and highest close; closes: the daily closes of a listing by date, those of the day itself and
    later left out.
    """
    day = pd.Timestamp(day)
    earlier = closes[closes.index < day].dropna()
    extremes = {}
    for months in WINDOW_MONTHS:
        start = day - pd.DateOffset(months=months)
        if earlier.empty or earlier.index[0] > start:
            continue  # history shorter than the window
        window = earlier[earlier.index >= start]
        if window.empty:  # the history stops before the window
            continue
        extremes[months] = (window.idxmin(), window.idxmax())
    return extremes


def breaches(ticker: str, closes: pd.Series, price: float, price_at: datetime, currency: str = '') -> list[Breach]:
    """The breaches of a price (at most one low and one high, each for the longest window reached), against the
    closes before its day (see window_extremes); price and closes in the given currency.
    """
    extremes = window_extremes(closes, price_at.date())
    found = []
    for kind in AlertKind:
        for months in WINDOW_MONTHS:  # longest first
            if months not in extremes:
                continue
            extreme_day = extremes[months][0 if kind == AlertKind.LOW else 1]
            extreme = float(closes[extreme_day])
            if (price <= extreme) if kind == AlertKind.LOW else (price >= extreme):
                found.append(
                    Breach(ticker, kind, months, float(price), price_at, extreme, extreme_day.date(), currency)
                )
                break
    return found
