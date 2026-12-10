"""The account ledger: what every broker's data is translated into, and all the account backtest reads.

A broker adapter (brokers.base) reads its own records (statements, transactions, product information) and gives:

- trades, by time: day (date without time), instrument, units (bought: positive), amount_base and fees_base (the
  cash flows of the trade and of its fees in the base currency of the account; out of the account: negative). Splits
  and product changes are applied already: the units are those of the instrument as held today.
- cash events, by booking time: kind (CashKind), value_date, instrument (dividends: the instrument paying it; others:
  missing), currency, amount (in that currency; out of the account: negative) and amount_base: the amount in the base
  currency when the broker's records fix it (e.g. the rate a dividend was converted at), missing otherwise (the
  backtest converts it at the market rate of its day).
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
    ACCOUNT_COST = 'account cost'  # interest on cash, fees of no instrument: part of the performance


TRADE_COLUMNS = ['day', 'instrument', 'units', 'amount_base', 'fees_base']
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

    def cash_of(self, kind: CashKind) -> pd.DataFrame:
        """The cash events of one kind (a copy), in their order."""
        return self.cash.loc[self.cash['kind'] == kind, :].copy()


def market_rates(days: pd.Series, currencies: pd.Series, fx_rates: pd.DataFrame, base: str) -> np.ndarray:
    """The market rate into the base currency of each (day, currency): fx_rates on that day."""
    return np.array(
        [fx_rates.loc[day, f'{currency}/{base}'] for day, currency in zip(days, currencies, strict=True)],
        dtype=float,
    )
