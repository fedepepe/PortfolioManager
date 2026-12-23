"""The interface of a broker adapter, and the adapter of each account's broker."""

from typing import Protocol

import pandas as pd

from portfolio_manager.brokers.ledger import AccountLedger
from portfolio_manager.config.accounts import Account, Brokers

# the details of an instrument shown by the dashboard (BrokerAdapter.instruments)
INSTRUMENT_COLUMNS = ['name', 'symbol', 'isin', 'currency', 'product_type']


class BrokerAdapter(Protocol):
    """What the rest of the project needs from a broker."""

    def connect(self, account: Account) -> Account:
        """Log in (checking the credentials) and read the account information; returns the account with its base
        currency.
        """
        ...

    def update(self, account: Account) -> Account:
        """Download the account's new records into the database; returns the account with its base currency."""
        ...

    def ledger(self, account: Account) -> AccountLedger:
        """The account's saved records as a ledger (no download)."""
        ...

    def instruments(self, account: Account) -> pd.DataFrame:
        """The saved details of the instruments traded in the account, by the ledger's instrument id: name, symbol,
        isin, currency and product_type (STOCK, ETF, BOND, ...; see INSTRUMENT_COLUMNS).
        """
        ...

    def yahoo_listings(self, account: Account) -> dict:
        """The Yahoo Finance listing (ticker) of each instrument of the account that has one, by instrument id."""
        ...


def broker_adapter(account: Account) -> BrokerAdapter:
    """The adapter of the account's broker (NotImplementedError for a broker not supported yet)."""
    # imported here: the broker packages import the storage, which imports their definitions
    if account.broker == Brokers.DEGIRO:
        from portfolio_manager.brokers.degiro.adapter import DegiroAdapter

        return DegiroAdapter()
    if account.broker == Brokers.IBKR:
        from portfolio_manager.brokers.ibkr.adapter import IbkrAdapter

        return IbkrAdapter()
    raise NotImplementedError(f'{account.broker.value} accounts are not supported yet')


def connect_account(account: Account) -> Account:
    """Log in to the account's broker; returns the account with its base currency."""
    return broker_adapter(account).connect(account)
