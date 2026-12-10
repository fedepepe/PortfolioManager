"""Portfolio replaying the trades of an account (its ledger's)."""

import numpy as np
import pandas as pd

from portfolio_manager.backtest.portfolio import PortfolioGeneric


class AccountPortfolio(PortfolioGeneric):
    """Portfolio whose positions follow the trades of an account."""

    def rebalance(self, trades: pd.DataFrame | None = None):
        """Apply the trades of one day (ledger trades: instrument, units, amount_base, fees_base): units, trade values
        and fees.
        """
        self.txn_values = np.zeros(len(self.tickers))
        self.txn_costs = np.zeros(len(self.tickers))
        self.current_units = self.previous_units.copy()
        for instrument, units, amount, fees in zip(
            trades['instrument'], trades['units'], trades['amount_base'], trades['fees_base'], strict=True
        ):
            idx = self.tickers.index(instrument)
            self.current_units[idx] += units
            self.txn_values[idx] += amount
            self.txn_costs[idx] += fees
        self.add_cash(self.txn_values.sum() + self.txn_costs.sum())
        self.previous_units = self.current_units.copy()
