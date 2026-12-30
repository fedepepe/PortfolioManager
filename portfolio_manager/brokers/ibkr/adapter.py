"""The Interactive Brokers adapter (brokers.base.BrokerAdapter): the reports of the account's Activity Flex Query,
downloaded with the Flex Web Service and saved as IBKR sent them.
"""

import dataclasses
import logging
from datetime import date, timedelta

import pandas as pd

from portfolio_manager.brokers.ibkr.flex import (
    FlexCredentials,
    download_periods,
    download_report,
    flex_credentials,
    split_period,
    statement_info,
)
from portfolio_manager.brokers.ibkr.ledger import ibkr_instruments, ibkr_ledger
from portfolio_manager.brokers.ledger import AccountLedger
from portfolio_manager.config.accounts import Account, attach_default_benchmark
from portfolio_manager.storage.queries import (
    query_ibkr_flex_periods,
    query_ibkr_flex_reports,
    save_ibkr_flex_report,
    update_account_currency,
)
from portfolio_manager.utils.progress import report_step

logger = logging.getLogger(__name__)

OVERLAP_DAYS = 7  # recent days downloaded again at each update: IBKR may correct them


def download_reports(account: Account, today: date | None = None) -> int:
    """Download the account's reports not saved yet (up to yesterday; the first time, back to the account's opening);
    returns how many were saved.
    """
    credentials = flex_credentials(account.credentials_file)
    last_day = (today or date.today()) - timedelta(days=1)
    saved = query_ibkr_flex_periods(account.name)
    periods = download_periods(saved, last_day, OVERLAP_DAYS)
    for from_date, to_date in periods:
        save_report(account, credentials, from_date, to_date)
    if not saved and periods:  # the first download: the years before, back to the account's opening
        first_report = query_ibkr_flex_reports(account.name)[-1]
        opened = statement_info(first_report)['date_opened']
        earlier = split_period(opened, periods[0][0] - timedelta(days=1)) if opened is not None else []
        for from_date, to_date in earlier:
            save_report(account, credentials, from_date, to_date)
        periods += earlier
    return len(periods)


def save_report(account: Account, credentials: FlexCredentials, from_date: date, to_date: date):
    """Download and save the account's report of a period."""
    save_ibkr_flex_report(account.name, from_date, to_date, download_report(credentials, from_date, to_date))
    logger.info('%s: IBKR report %s to %s saved', account.name, from_date, to_date)


def base_currency(account: Account) -> str | None:
    """The base currency of the account in its latest saved report."""
    for xml in reversed(query_ibkr_flex_reports(account.name)):
        currency = statement_info(xml)['currency']
        if currency:
            return currency
    return None


class IbkrAdapter:
    """Interactive Brokers accounts: the Flex Web Service (token and query id in the credentials file)."""

    def connect(self, account: Account) -> Account:
        """Download the reports (checking the token and the query); saves the base currency of the account."""
        return self.update(account)

    def update(self, account: Account) -> Account:
        """Download the new reports; saves the base currency of the account (ValueError if it changed)."""
        report_step('Downloading the IBKR reports…')
        download_reports(account)
        report_step('Checking the base currency…')
        currency = base_currency(account)
        if currency is None:
            raise ValueError(
                f'{account.name}: the IBKR report has no base currency (add the Account Information section to the '
                'Flex Query)'
            )
        if account.currency is None:
            update_account_currency(account.name, currency)
            account = dataclasses.replace(account, currency=currency)
            attach_default_benchmark(account)
        elif account.currency != currency:
            raise ValueError(f'{account.name} is saved with currency {account.currency}, but IBKR reports {currency}')
        return account

    def ledger(self, account: Account) -> AccountLedger:
        """The saved reports as a ledger (see brokers.ibkr.ledger)."""
        return ibkr_ledger(account)

    def instruments(self, account: Account) -> pd.DataFrame:
        """The instruments of the saved reports, by contract id (see brokers.ibkr.ledger)."""
        return ibkr_instruments(account)

    def yahoo_listings(self, account: Account) -> dict[int, str]:
        """None yet: the IBKR instruments are not mapped to Yahoo Finance listings."""
        return {}
