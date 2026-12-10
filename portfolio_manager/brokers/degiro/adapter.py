"""The Degiro broker adapter (brokers.base.BrokerAdapter)."""

from portfolio_manager.brokers.degiro.charts import fetch_fx_charts, fetch_portfolio_charts
from portfolio_manager.brokers.degiro.connection import connect_account, get_degiro_connection
from portfolio_manager.brokers.degiro.ledger import degiro_ledger
from portfolio_manager.brokers.degiro.products import fetch_portfolio_products_info
from portfolio_manager.brokers.degiro.transactions import fetch_account_movements, fetch_tx_history
from portfolio_manager.brokers.ledger import AccountLedger
from portfolio_manager.config.accounts import Account


class DegiroAdapter:
    """Degiro accounts: the Degiro API (login with the credentials file of the account)."""

    def connect(self, account: Account) -> Account:
        """Log in; saves the base currency of the account and the currency pairs."""
        return connect_account(account)

    def update(self, account: Account) -> Account:
        """Download the transactions, products, cash movements and charts (one login)."""
        conn = get_degiro_connection(account=account)
        account = connect_account(account, conn=conn)
        fetch_tx_history(account=account, degiro_conn=conn)
        fetch_portfolio_products_info(account=account, degiro_conn=conn)
        fetch_account_movements(account=account, degiro_conn=conn)
        fetch_portfolio_charts(account=account, degiro_conn=conn)
        fetch_fx_charts(account=account, degiro_conn=conn)
        return account

    def ledger(self, account: Account) -> AccountLedger:
        """The saved records as a ledger (see brokers.degiro.ledger)."""
        return degiro_ledger(account)
