"""The price alert monitor, a process of its own (python tasks.py monitor-alerts; at most one runs, see
run_alert_monitor): while switched on (Alerts page) and during the European market hours, it polls the latest prices of
the watchlist every POLL_EVERY, records the breaches of the alert rule (alerts.rules) and sends them by Telegram.

From WAKE_BEFORE before the opening to the close it keeps Windows from going to sleep, and lets it sleep again
outside them or when switched off. It cannot wake the computer itself: its scheduled task (alerts.logon_task) does, at
the start of that time on weekdays, and the monitor then keeps it awake. It looks at the switch every SWITCH_CHECK,
and records what it did (with the time: it is running) for the Alerts page. An alert not sent (Telegram not reached
or not configured) is sent at the next poll. The daily closes the rule compares with are the stored ones, kept up to
date by the background update of the prices of the dashboard (analytics.price_updates, the watchlist first).
"""

import logging
import os
import time as clock
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from portfolio_manager.alerts.currency import PRICE_COLUMNS, conversion, converted_closes, history_of, live_currencies
from portfolio_manager.alerts.rules import WINDOW_MONTHS, AlertKind, Breach, breaches
from portfolio_manager.alerts.telegram import send_message
from portfolio_manager.config.settings import DATA_DIR
from portfolio_manager.market_data.history import adjusted_close, download_history, listing_currencies, missing_days
from portfolio_manager.market_data.yahoo import latest_prices
from portfolio_manager.storage.queries import (
    mark_price_alert_sent,
    query_alert_monitor_on,
    query_price_alerts,
    query_watchlist,
    query_yahoo_instruments,
    query_yahoo_prices,
    save_alert_monitor_status,
    save_price_alert,
)
from portfolio_manager.utils.logs import hide_secrets
from portfolio_manager.utils.power import keep_awake
from portfolio_manager.utils.single_instance import single_instance

logger = logging.getLogger(__name__)

MARKET_TIME_ZONE = ZoneInfo('Europe/Zurich')
MARKET_OPEN = time(9, 0)  # European market hours, weekdays (holidays: no new prices, no alerts)
MARKET_CLOSE = time(17, 30)
POLL_EVERY = timedelta(minutes=5)
# the scheduled task wakes the computer this long before the opening, and the monitor keeps it awake from then (a
# computer woken by a timer and left alone sleeps again within minutes)
GAPS_KEPT = timedelta(hours=1)  # the closes missing from the stored ones are looked up again after this
WAKE_BEFORE = timedelta(minutes=10)
SWITCH_CHECK = timedelta(minutes=1)  # between two looks at the switch (and two records of the status)
# a listing whose last stored close is older is not checked (its windows would miss recent closes); a week covers
# weekends and holidays
MAX_CLOSE_AGE = timedelta(days=7)
# the monitor counts as running if it recorded its status this recently (a pass may wait for a slow download)
RUNNING_TIMEOUT = timedelta(minutes=5)
LOCK_FILE = os.path.join(DATA_DIR, 'alert_monitor.lock')  # held by the running monitor
LOG_FILE = os.path.join(DATA_DIR, 'alert_monitor.log')
MONITOR_COMMAND = 'python tasks.py monitor-alerts'


def market_open(now: datetime) -> bool:
    """True during the market hours (now: in the market time zone)."""
    return now.weekday() < 5 and MARKET_OPEN <= now.time() < MARKET_CLOSE


def wake_time() -> time:
    """The start of the time the computer is kept awake, WAKE_BEFORE before the opening (market time zone)."""
    return (datetime.combine(datetime.min.date(), MARKET_OPEN) - WAKE_BEFORE).time()


def awake_hours(now: datetime) -> bool:
    """True from wake_time to the close, on weekdays (now: in the market time zone)."""
    return now.weekday() < 5 and wake_time() <= now.time() < MARKET_CLOSE


def next_opening(now: datetime) -> datetime:
    """The next start of the market hours after now (now, if they are open)."""
    if market_open(now):
        return now
    day = now.date() if now.time() < MARKET_OPEN else now.date() + timedelta(days=1)
    while day.weekday() >= 5:
        day += timedelta(days=1)
    return datetime.combine(day, MARKET_OPEN, tzinfo=now.tzinfo)


def alert_message(breach: Breach, name: str | None = None) -> str:
    """The text of an alert, e.g. 'IWDA.L (iShares Core MSCI World): 12-month low in CHF ...', with the listing's
    own price when the alert is in another currency.
    """
    label = f'{breach.ticker} ({name})' if name else breach.ticker
    extreme = 'lowest' if breach.kind == AlertKind.LOW else 'highest'
    unit = f' {breach.currency}' if breach.currency else ''
    own = ''
    if breach.listing_price is not None:
        own = f' ({breach.listing_price:,.2f} {breach.listing_currency})'
    return (
        f'{label}: {breach.window_months}-month {breach.kind.value}{" in " + breach.currency if unit else ""}\n'
        f'{breach.price:,.2f}{unit}{own} at {breach.price_at:%H:%M} on {breach.price_at:%d %b %Y}; '
        f'{extreme} adjusted close {breach.extreme:,.2f}{unit} on {breach.extreme_day:%d %b %Y}'
    )


@dataclass(frozen=True)
class MonitorStatus:
    """What the monitor did last (recorded for the Alerts page)."""

    keeping_awake: bool = False
    last_poll: datetime | None = None
    prices: int = 0  # prices of today received at the last poll
    stale: tuple[str, ...] = ()  # listings not checked at the last poll: their stored closes are not up to date
    last_error: str | None = None  # of the last poll or sending (None: they succeeded)


def missing_closes(ticker: str, history: pd.DataFrame, start: date) -> pd.DataFrame:
    """The days since start without a close in the stored history of a listing (history: PRICE_COLUMNS by date), with
    their close and distributions (PRICE_COLUMNS by date), for the check of a breach only (kept in memory, never
    stored): the official closes Yahoo published since the last update of the stored history (its daily bars
    downloaded again: e.g. those of the European listings, some days published after the opening), then, for the
    trading days still without a close in Yahoo's daily bars, the last price of their hourly bars
    (market_data.history.missing_days; no distributions).
    """
    stored = history.index[history['close'].notna()]
    official = download_history(ticker, start=start).reindex(columns=PRICE_COLUMNS)
    official = official[official['close'].notna() & ~official.index.isin(stored)]
    known = pd.DataFrame({'close': 1.0}, index=stored.union(official.index))
    hourly = missing_days(ticker, known, start).reindex(columns=PRICE_COLUMNS)
    hourly[['dividend', 'capital_gain']] = float('nan')
    if not official.empty or not hourly.empty:
        logger.info(
            'Price alerts: %s checked with the closes published since the last update (%s) and the last hourly prices '
            "of the days without a close in Yahoo's daily bars (%s)",
            ticker,
            ', '.join(f'{d:%d %b}' for d in official.index) or 'none',
            ', '.join(f'{d:%d %b}' for d in hourly.index) or 'none',
        )
    return pd.concat([official, hourly]).sort_index().astype(float)


class AlertMonitor:
    """Polls the watchlist (see the module); the clock, the prices, the closes missing from the stored ones, the
    sending and the keep-awake function can be replaced (tests).
    """

    def __init__(
        self,
        now: Callable[[], datetime] = lambda: datetime.now(MARKET_TIME_ZONE),
        prices: Callable[[list[str]], dict] = latest_prices,
        notify: Callable[[str], None] = send_message,
        awake: Callable[[bool], bool] = keep_awake,
        missing: Callable[[str, pd.DataFrame, date], pd.DataFrame] = missing_closes,
    ):
        self._now, self._prices, self._notify, self._awake, self._missing = now, prices, notify, awake, missing
        self._keeping_awake = False
        self._gaps: dict[str, tuple[datetime, pd.DataFrame]] = {}  # the missing closes of a listing, when looked up
        self.status = MonitorStatus()

    def run(self, passes: int | None = None):
        """Run the passes, SWITCH_CHECK apart (forever without a number); the computer may sleep again at the end."""
        done = 0
        try:
            while passes is None or done < passes:
                try:
                    self.step()
                except Exception as e:  # keep monitoring after an unexpected error
                    logger.exception('Price alert monitor failed')
                    self.status = replace(self.status, last_error=hide_secrets(str(e)))
                    self.record()
                done += 1
                if passes is None or done < passes:
                    clock.sleep(SWITCH_CHECK.total_seconds())
        finally:
            self._keep_awake(False)

    def step(self):
        """One pass: keep the computer awake only while switched on, from wake_time to the close; then, if a poll is
        due (the market open), poll and send; record the status.
        """
        now = self._now()
        on = query_alert_monitor_on()
        self._keep_awake(on and awake_hours(now))
        last_poll = self.status.last_poll
        if on and market_open(now) and (last_poll is None or now - last_poll >= POLL_EVERY - timedelta(seconds=1)):
            error = self.poll(now)
            error = self.send_unsent() or error
            self.status = replace(self.status, last_error=error)
        self.record()

    def record(self):
        """Record the status, with the time (the monitor is running)."""
        status = self.status
        save_alert_monitor_status(
            {
                'seen_at': self._now().replace(tzinfo=None),
                'keeping_awake': self._keeping_awake,
                'last_poll': status.last_poll.replace(tzinfo=None) if status.last_poll is not None else None,
                'prices': status.prices,
                'stale': ','.join(status.stale),
                'last_error': status.last_error,
            }
        )

    def _keep_awake(self, on: bool):
        """Ask Windows to stay awake, or let it sleep again, when that changes."""
        if on == self._keeping_awake:
            return
        accepted = self._awake(on)
        self._keeping_awake = on and accepted
        logger.info('Price alerts: %s', 'keeping the computer awake' if self._keeping_awake else 'sleep allowed')

    def poll(self, now: datetime) -> str | None:
        """Record the breaches of the latest prices of the watchlist, each entry in its currency (alerts.currency);
        returns the error, if any.
        """
        entries = query_watchlist()
        if not entries:
            self.status = replace(self.status, last_poll=now, prices=0)
            return None
        tickers = sorted({ticker for ticker, _ in entries})
        currencies, live_in = listing_currencies(tickers), live_currencies(tickers)
        conversions = {(t, c): conversion(currencies[t], c) for t, c in entries if t in currencies}
        live_conversions = {(t, c): conversion(live_in[t], c) for t, c in entries if t in live_in}
        pairs = {pair for pair, _ in [*conversions.values(), *live_conversions.values()] if pair is not None}
        pairs = sorted(pairs)
        try:
            prices = self._prices(tickers + pairs)
        except Exception as e:
            logger.warning('Price alerts: prices not received: %s', e)
            self.status = replace(self.status, last_poll=now, prices=0)
            return hide_secrets(f'Prices not received: {e}')
        start = (pd.Timestamp(now.date()) - pd.DateOffset(months=max(WINDOW_MONTHS), days=7)).date()
        stored = query_yahoo_prices(tickers + pairs, start=start, columns=PRICE_COLUMNS)
        today = pd.Timestamp(now.date())
        histories = {t: h[h.index < today] for t, h in ((t, history_of(stored, t)) for t in tickers + pairs)}
        earlier = {t: adjusted_close(h) for t, h in histories.items()}  # closes adjusted for distributions
        fresh = {t for t, s in earlier.items() if not s.empty and s.index[-1] >= today - MAX_CLOSE_AGE}
        received, stale = 0, []
        for ticker, currency in entries:
            if ticker not in prices:
                continue
            price, at = prices[ticker]
            price_at = _market_time(at)
            if price_at.date() != now.date():  # not traded today yet (e.g. a US listing in the morning)
                continue
            received += 1
            if (ticker, currency) not in conversions:  # currency of the listing unknown
                stale.append(f'{ticker} ({currency})')
                continue
            pair, factor = conversions[(ticker, currency)]
            live_pair, live_factor = live_conversions[(ticker, currency)]
            rate = self._rate(live_pair, prices, earlier, fresh, now)
            if ticker not in fresh or (pair is not None and pair not in fresh) or rate is None:
                stale.append(f'{ticker} ({currency})')
                continue
            rates = earlier[pair] if pair is not None else None
            series = converted_closes(earlier[ticker], factor, rates)
            in_currency = price * live_factor * rate  # the live price, in its own currency (live_currencies)
            found = breaches(ticker, series, in_currency, price_at.to_pydatetime(), currency)
            if found:  # checked again with the days Yahoo's daily bars miss (one of them may hold the extreme)
                gaps = self._missing_closes(ticker, histories[ticker], start, now)
                if not gaps.empty:  # their closes and distributions, the stored ones kept where they have none
                    filled = adjusted_close(gaps.combine_first(histories[ticker]))
                    series = converted_closes(filled, factor, rates)
                    found = breaches(ticker, series, in_currency, price_at.to_pydatetime(), currency)
            for breach in found:
                if live_pair is not None or live_factor != 1.0:
                    breach = replace(breach, listing_price=float(price), listing_currency=live_in[ticker])
                if save_price_alert(breach, detected_at=now.replace(tzinfo=None)):
                    logger.info('Price alert: %s', alert_message(breach).replace('\n', ', '))
        self.status = replace(self.status, last_poll=now, prices=received, stale=tuple(stale))
        return None

    def _missing_closes(self, ticker: str, history: pd.DataFrame, start: date, now: datetime) -> pd.DataFrame:
        """The closes missing from the stored ones of a listing (see missing_closes), looked up again after
        GAPS_KEPT (Yahoo may publish a close meanwhile); none if the lookup fails (logged; tried again at the next
        poll).
        """
        looked_up = self._gaps.get(ticker)
        if looked_up is None or looked_up[0].date() != now.date() or now - looked_up[0] >= GAPS_KEPT:
            try:
                self._gaps[ticker] = (now, self._missing(ticker, history, start))
            except Exception as e:
                logger.warning('Price alerts: missing closes of %s not checked: %s', ticker, e)
                return pd.DataFrame(columns=PRICE_COLUMNS)
        return self._gaps[ticker][1]

    @staticmethod
    def _rate(pair: str | None, prices: dict, earlier: dict, fresh: set, now: datetime) -> float | None:
        """The exchange rate of a pair now: today's, otherwise its last close (None if not recent); 1 without one."""
        if pair is None:
            return 1.0
        pair_price = prices.get(pair)
        if pair_price is not None and _market_time(pair_price[1]).date() == now.date():
            return pair_price[0]
        return float(earlier[pair].iloc[-1]) if pair in fresh else None

    def send_unsent(self) -> str | None:
        """Send the alerts not sent yet, from the oldest; stops at the first failure and returns its error."""
        unsent = query_price_alerts(unsent_only=True)
        if not unsent:
            return None
        info = query_yahoo_instruments(sorted({breach.ticker for breach, _ in unsent}))
        for breach, _ in unsent:
            row = info.loc[breach.ticker] if breach.ticker in info.index else pd.Series(dtype=object)
            name = next((n for n in (row.get('name_short'), row.get('name_long')) if isinstance(n, str) and n), None)
            try:
                self._notify(alert_message(breach, name))
            except Exception as e:
                logger.warning('Price alerts: not sent: %s', hide_secrets(str(e)))
                return hide_secrets(f'Alerts not sent: {e}')
            mark_price_alert_sent(breach, sent_at=self._now().replace(tzinfo=None))
        return None


def _market_time(at) -> pd.Timestamp:
    """A time of a price in the market time zone, without zone."""
    at = pd.Timestamp(at)
    return (at.tz_convert(MARKET_TIME_ZONE) if at.tz is not None else at).tz_localize(None)


def run_alert_monitor():
    """Run the monitor until the process is stopped; exits at once if another monitor is running."""
    with single_instance(LOCK_FILE):
        logger.info('Price alert monitor started')
        AlertMonitor().run()


def monitor_running(status: dict | None, now: datetime) -> bool:
    """Whether the monitor recorded its status recently (now: market time, without zone)."""
    return status is not None and now - status['seen_at'] <= RUNNING_TIMEOUT
