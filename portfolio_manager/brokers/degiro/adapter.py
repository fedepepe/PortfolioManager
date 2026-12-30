"""The Degiro broker adapter (brokers.base.BrokerAdapter)."""

import pandas as pd

from portfolio_manager.brokers.degiro.charts import fetch_fx_charts, fetch_portfolio_charts
from portfolio_manager.brokers.degiro.connection import connect_account, get_degiro_connection
from portfolio_manager.brokers.degiro.ledger import degiro_ledger
from portfolio_manager.brokers.degiro.products import fetch_portfolio_products_info, load_portfolio_products
from portfolio_manager.brokers.degiro.transactions import fetch_account_movements, fetch_tx_history
from portfolio_manager.brokers.ledger import AccountLedger
from portfolio_manager.config.accounts import Account
from portfolio_manager.storage.queries import query_account_product_ids, query_degiro_yahoo_map
from portfolio_manager.utils.progress import report_step


class DegiroAdapter:
    """Degiro accounts: the Degiro API (login with the credentials file of the account)."""

    def connect(self, account: Account) -> Account:
        """Log in; saves the base currency of the account and the currency pairs."""
        return connect_account(account)

    def update(self, account: Account) -> Account:
        """Download the transactions, products, cash movements and charts (one login)."""
        report_step('Connecting to Degiro…')
        conn = get_degiro_connection(account=account)
        account = connect_account(account, conn=conn)
        report_step('Downloading transactions…')
        fetch_tx_history(account=account, degiro_conn=conn)
        report_step('Downloading product details…')
        fetch_portfolio_products_info(account=account, degiro_conn=conn)
        report_step('Downloading cash movements…')
        fetch_account_movements(account=account, degiro_conn=conn)
        report_step('Downloading Degiro prices…')
        fetch_portfolio_charts(account=account, degiro_conn=conn)
        report_step('Downloading exchange rates…')
        fetch_fx_charts(account=account, degiro_conn=conn)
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
