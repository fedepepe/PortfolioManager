"""The account ledger: what every broker's data is translated into, and all the account backtest reads.

A broker adapter (brokers.base) reads its own records (statements, transactions, product information) and gives:

- trades, by time: day (date without time), instrument, units (bought: positive), currency (of the cash the trade
  settles in), amount and fees (the cash flows of the trade and of its fees in that currency; out of the account:
  negative), amount_base and fees_base (the same in the base currency of the account when the broker's records fix
  them, missing otherwise). Splits and product changes are applied already: the units are those of the instrument as
  held today.
- cash events, by booking time: kind (CashKind), value_date, instrument (dividends: the instrument paying it; others:
  missing), currency, amount (in that currency; out of the account: negative) and amount_base: the amount in the base
  currency when the broker's records fix it (e.g. the rate a dividend was converted at), missing otherwise. A currency
  conversion is two events, one per currency (the currency sold: negative), each with amount_base its value at the
  market rate (missing: of its day): the sum of the two is the cost of the conversion, one of the other account costs.
- cash_currencies: the currencies the account keeps cash in (None: every currency of its trades and cash events).
  Amounts in another currency are credited in the base currency on arrival, at their amount_base (e.g. Degiro
  converting a foreign dividend automatically). Missing base amounts are converted at the market rate of their day.
- instruments, by instrument id (the backtest columns, in their order): symbol, currency.
- prices: date x instrument id, in the currency of the instrument.
- fx_rates: date x {currency}/{base}, the market rates of the foreign currencies (and a column of ones for the base).
- adjusted_prices: date x instrument id, adjusted closing prices in the base currency (instruments without them are
  missing), or None.
"""

from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd


class CashKind(str, Enum):
    """Kinds of cash events."""

    DIVIDEND = 'dividend'  # dividends, coupons and their withholding taxes (of an instrument)
    DEPOSIT = 'deposit'  # deposits and withdrawals (in the base currency): left out of the performance
    # fees of no instrument (the costs of the trades are in the trades): part of the performance
    OTHER_ACCOUNT_COST = 'other account cost'
    # interest on cash, paid or received (and the result of a fund holding the cash in its place): part of the
    # performance, the result of the cash with the rate moves on the foreign cash
    INTEREST = 'interest'
    CONVERSION = 'conversion'  # one leg of a currency conversion: its rate against the market's: an other account cost


TRADE_COLUMNS = ['day', 'instrument', 'units', 'currency', 'amount', 'fees', 'amount_base', 'fees_base']
CASH_COLUMNS = ['kind', 'value_date', 'instrument', 'currency', 'amount', 'amount_base']


@dataclass
class AccountLedger:
    """Trades, cash events, instruments and market data of an account (see the module)."""

    trades: pd.DataFrame
    cash: pd.DataFrame
    instruments: pd.DataFrame
    prices: pd.DataFrame
    fx_rates: pd.DataFrame
    adjusted_prices: pd.DataFrame | None = None
    cash_currencies: list[str] | None = None

    def cash_of(self, kind: CashKind) -> pd.DataFrame:
        """The cash events of one kind (a copy), in their order."""
        return self.cash.loc[self.cash['kind'] == kind, :].copy()


def market_rates(days: pd.Series, currencies: pd.Series, fx_rates: pd.DataFrame, base: str) -> np.ndarray:
    """The market rate into the base currency of each (day, currency): fx_rates on that day."""
    return np.array(
        [fx_rates.loc[day, f'{currency}/{base}'] for day, currency in zip(days, currencies, strict=True)],
        dtype=float,
    )
