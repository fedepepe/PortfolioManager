"""Portfolio replaying the trades of a Degiro account."""

import numpy as np
import pandas as pd

from portfolio_manager.backtest.portfolio import PortfolioGeneric
from portfolio_manager.brokers.degiro.transactions import TxHistFields


class PortfolioDegiro(PortfolioGeneric):
    """Portfolio whose positions follow the trades of a Degiro account."""

    def rebalance(self, tx_hist_df: pd.DataFrame | None = None):
        """Apply the trades of one day: units, trade values and fees."""
        self.txn_values = np.zeros(len(self.tickers))
        self.txn_costs = np.zeros(len(self.tickers))
        self.current_units = self.previous_units.copy()
        for n in range(len(tx_hist_df)):
            idx = self.tickers.index(tx_hist_df.iloc[n, :][TxHistFields.product_id])
            # units normally equal the quantity (quantity x price = total, up to rounding); bonds are quoted in %
            # of the nominal, so quantity x price is 100 times the total and the units follow from the total
            quantity = tx_hist_df.iloc[n, :][TxHistFields.quantity]
            price = tx_hist_df.iloc[n, :][TxHistFields.price]
            total = tx_hist_df.iloc[n, :][TxHistFields.total]
            if np.isclose(quantity * price, -total, rtol=1e-3):
                self.current_units[idx] += quantity
            else:
                self.current_units[idx] += -total / price
            self.txn_values[idx] += tx_hist_df.iloc[n, :][TxHistFields.total_in_base_currency]
            self.txn_costs[idx] += tx_hist_df.iloc[n, :][TxHistFields.total_fees_in_base_currency]
        self.add_cash(self.txn_values.sum() + self.txn_costs.sum())
        self.previous_units = self.current_units.copy()
