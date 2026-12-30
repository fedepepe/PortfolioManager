"""The Degiro broker adapter (brokers.base.BrokerAdapter)."""

from datetime import date, datetime, timedelta

import pandas as pd

from portfolio_manager.brokers.degiro.charts import fetch_fx_charts, fetch_portfolio_charts
from portfolio_manager.brokers.degiro.connection import connect_account, get_degiro_connection
from portfolio_manager.brokers.degiro.ledger import degiro_ledger
from portfolio_manager.brokers.degiro.products import fetch_portfolio_products_info, load_portfolio_products
from portfolio_manager.brokers.degiro.transactions import fetch_account_movements, fetch_tx_history
from portfolio_manager.brokers.ledger import AccountLedger
from portfolio_manager.config.accounts import Account
from portfolio_manager.storage.queries import (
    query_account_product_ids,
    query_degiro_download,
    query_degiro_yahoo_map,
    save_degiro_download,
)
from portfolio_manager.utils.progress import report_step

# an update downloads the records from DOWNLOAD_MARGIN before the last successful download: Degiro may book records
# days later with an earlier date, and the last price of a day downloaded during its session is not its close
DOWNLOAD_MARGIN = timedelta(days=7)


def download_since(account: Account) -> date | None:
    """The first day the next update of an account downloads (None: the full ten years, never downloaded before)."""
    times = query_degiro_download(account.name)
    return None if times is None else times.last_at.date() - DOWNLOAD_MARGIN


class DegiroAdapter:
    """Degiro accounts: the Degiro API (login with the credentials file of the account)."""

    def connect(self, account: Account) -> Account:
        """Log in; saves the base currency of the account and the currency pairs."""
        return connect_account(account)

    def update(self, account: Account, full: bool = False) -> Account:
        """Download the transactions, products, cash movements and charts (one login): those since shortly before the
        last successful download (see download_since), the full ten years with full or the first time.
        """
        started = datetime.now()
        since = None if full else download_since(account)
        report_step('Connecting to Degiro…')
        conn = get_degiro_connection(account=account)
        account = connect_account(account, conn=conn)
        report_step('Downloading transactions…')
        fetch_tx_history(account=account, degiro_conn=conn, since=since)
        report_step('Downloading product details…')
        fetch_portfolio_products_info(account=account, degiro_conn=conn)
        report_step('Downloading cash movements…')
        fetch_account_movements(account=account, degiro_conn=conn, since=since)
        report_step('Downloading Degiro prices…')
        fetch_portfolio_charts(account=account, degiro_conn=conn, since=since)
        report_step('Downloading exchange rates…')
        fetch_fx_charts(account=account, degiro_conn=conn, since=since)
        save_degiro_download(account.name, at=started, full=since is None)
        return account

    def ledger(self, account: Account) -> AccountLedger:
        """The saved records as a ledger (see brokers.degiro.ledger)."""
        return degiro_ledger(account)

    def instruments(self, account: Account) -> pd.DataFrame:
        """The saved Degiro products of the account (all their columns), by product id."""
        return load_portfolio_products(account=account)

    def yahoo_listings(self, account: Account) -> dict[int, str]:
        """The Yahoo Finance listings of the account's products found by the mapping (see README, Mapping)."""
        return query_degiro_yahoo_map(query_account_product_ids(account.name))
