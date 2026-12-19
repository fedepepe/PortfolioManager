"""Interactive Brokers Flex Web Service: the reports of an Activity Flex Query, read-only (no login, no trading).

The account's credentials file (in the credentials folder) holds {"token": "...", "query_id": "..."}: the Flex Web
Service token (a secret, valid up to a year, renewed in the Client Portal) and the id of the Activity Flex Query. A
report is requested (SendRequest: a reference code), then fetched once IBKR has generated it (GetStatement); a request
covers at most MAX_PERIOD_DAYS. The token travels in the URLs: hide_secrets removes it from logs and messages.
"""

import json
import os
import platform
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import requests

from portfolio_manager.config.settings import CREDENTIALS_DIR
from portfolio_manager.utils.logs import hide_secrets

FLEX_URL = 'https://ndcdyn.interactivebrokers.com/AccountManagement/FlexWebService'
FLEX_VERSION = '3'
MAX_PERIOD_DAYS = 365  # the longest period of one request (from and to dates included)
REQUEST_TIMEOUT = 60  # seconds
# IBKR's error codes worth waiting for: the report is being generated (1019), the server is busy or a part of the data
# is not ready yet (1001, 1004-1009, 1021), too many requests (1018)
RETRY_CODES = {'1001', '1004', '1005', '1006', '1007', '1008', '1009', '1018', '1019', '1021'}
RETRY_WAITS = [5, 5, 10, 10, 20, 30, 60, 60, 120, 120]  # seconds before each new attempt (about 7 minutes in all)
DATE_FORMATS = ['%Y%m%d', '%Y-%m-%d', '%m/%d/%Y', '%d/%m/%Y']  # of the dates in a report


class FlexError(Exception):
    """IBKR refused or could not deliver a report (message without the token)."""


@dataclass(frozen=True)
class FlexCredentials:
    """The token (left out of the text of the object, e.g. in a traceback) and the query id of an account."""

    token: str = field(repr=False)
    query_id: str


def flex_credentials(credentials_file: str, folder: str = CREDENTIALS_DIR) -> FlexCredentials:
    """The token and the query id of an account."""
    path = os.path.join(folder, credentials_file)
    if not os.path.isfile(path):
        raise FlexError(f'{credentials_file} is missing in the credentials folder')
    with open(path, encoding='utf-8') as f:
        values = json.load(f)
    if not values.get('token') or not values.get('query_id'):
        raise FlexError(f'{credentials_file} needs a token and a query_id')
    return FlexCredentials(str(values['token']), str(values['query_id']))


def _call(endpoint: str, params: dict) -> ET.Element:
    """One request to the Flex Web Service; the XML root of the response."""
    headers = {'User-Agent': f'Python/{platform.python_version()}'}  # required by IBKR
    try:
        response = requests.get(f'{FLEX_URL}/{endpoint}', params=params, headers=headers, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        return ET.fromstring(response.content)
    except (requests.RequestException, ET.ParseError) as e:
        raise FlexError(hide_secrets(f'IBKR Flex Web Service not reached: {e}')) from None


def _error(root: ET.Element) -> tuple[str, str] | None:
    """The error code and message of a response (None: no error)."""
    if root.tag != 'FlexStatementResponse' or root.findtext('Status') == 'Success':
        return None
    return root.findtext('ErrorCode', ''), root.findtext('ErrorMessage', '')


def explain(code: str, message: str) -> str:
    """An error of IBKR as text, with what to do for the usual ones."""
    hints = {
        '1012': 'the token has expired: generate a new one in the Client Portal and put it in the credentials file',
        '1013': 'the token is restricted to another IP address',
        '1014': 'the query id is not valid',
        '1015': 'the token is not valid',
    }
    hint = f' ({hints[code]})' if code in hints else ''
    return hide_secrets(f'IBKR error {code}: {message}{hint}')


def download_report(
    credentials: FlexCredentials, from_date: date, to_date: date, sleep: Callable[[float], None] = time.sleep
) -> str:
    """The XML of the report of the query for a period (at most MAX_PERIOD_DAYS), FlexError if IBKR cannot deliver
    it; waits while IBKR generates it.
    """
    if (to_date - from_date).days + 1 > MAX_PERIOD_DAYS:
        raise ValueError(f'A Flex request covers at most {MAX_PERIOD_DAYS} days: {from_date} to {to_date}')
    params = {
        't': credentials.token,
        'q': credentials.query_id,
        'v': FLEX_VERSION,
        'fd': f'{from_date:%Y%m%d}',
        'td': f'{to_date:%Y%m%d}',
    }
    reference = _retrying(lambda: _call('SendRequest', params), sleep)
    code = reference.findtext('ReferenceCode')
    if not code:
        raise FlexError('IBKR sent no reference code for the report')
    statement_params = {'t': credentials.token, 'q': code, 'v': FLEX_VERSION}
    report = _retrying(lambda: _call('GetStatement', statement_params), sleep)
    if report.tag != 'FlexQueryResponse':
        raise FlexError(f'Unexpected answer of IBKR: <{report.tag}>')
    return ET.tostring(report, encoding='unicode')


def _retrying(request: Callable[[], ET.Element], sleep: Callable[[float], None]) -> ET.Element:
    """The response of a request, asked again while IBKR answers with an error worth waiting for."""
    for wait in [*RETRY_WAITS, None]:
        root = request()
        error = _error(root)
        if error is None:
            return root
        if error[0] not in RETRY_CODES or wait is None:
            raise FlexError(explain(*error))
        sleep(wait)
    raise AssertionError('unreachable')


def parse_date(text: str | None) -> date | None:
    """A date of a report (None if empty or not a date)."""
    if not text:
        return None
    text = text.split(';')[0].split(',')[0].strip()  # without a time
    for date_format in DATE_FORMATS:
        try:
            return datetime.strptime(text, date_format).date()
        except ValueError:
            continue
    return None


def statement_info(xml: str) -> dict:
    """Base currency and opening date of the account (from the Account Information section), and the period of the
    report; None where missing.
    """
    root = ET.fromstring(xml)
    statement = root.find('.//FlexStatement')
    info = root.find('.//AccountInformation')
    return {
        'currency': info.get('currency') if info is not None else None,
        'date_opened': parse_date(info.get('dateOpened')) if info is not None else None,
        'from_date': parse_date(statement.get('fromDate')) if statement is not None else None,
        'to_date': parse_date(statement.get('toDate')) if statement is not None else None,
    }


def split_period(first_day: date, last_day: date) -> list[tuple[date, date]]:
    """The period from the first to the last day (included) in periods of at most MAX_PERIOD_DAYS."""
    periods = []
    start = first_day
    while start <= last_day:
        end = min(start + timedelta(days=MAX_PERIOD_DAYS - 1), last_day)
        periods.append((start, end))
        start = end + timedelta(days=1)
    return periods


def download_periods(saved: list[tuple[date, date]], last_day: date, overlap_days: int) -> list[tuple[date, date]]:
    """The periods to download up to the last day: from the end of the saved reports less overlap_days (IBKR may
    correct recent days), or, without saved reports, the year before the last day.
    """
    if saved:
        start = max(to for _, to in saved) - timedelta(days=overlap_days)
    else:
        start = last_day - timedelta(days=MAX_PERIOD_DAYS - 1)
    return split_period(start, last_day)
