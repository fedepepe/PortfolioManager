"""Portfolio replaying the trades of an account (its ledger's), with cash in several currencies."""

import numpy as np
import pandas as pd

from portfolio_manager.backtest.portfolio import PortfolioGeneric


class AccountPortfolio(PortfolioGeneric):
    """Portfolio whose positions follow the trades of an account. The cash of the base currency is the generic one;
    each foreign currency has its own balance, valued at the rates of the day (start_day).

    The currency result of a day: the change of the rates on the foreign balances of the day before, plus, for each
    cash flow booked, its value at the rate of the day less the base amount counted for it elsewhere (in the PnL of an
    instrument, the account costs or the deposits; conversions: nothing). With it, the PnLs, the account costs, the
    deposits and the currency result add up to the change of the NAV.
    """

    def __init__(
        self,
        *args,
        foreign_currencies: list[str] | tuple = (),
        initial_foreign_cash: dict[str, float] | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        initial_foreign_cash = initial_foreign_cash or {}
        # every foreign currency the account keeps cash in, from the start (without any: no currency result)
        self.foreign_cash: dict[str, float] = {c: initial_foreign_cash.get(c, 0.0) for c in foreign_currencies}
        self.rates: dict[str, float] = {}  # rate of each foreign currency on the current day
        self.currency_result = 0.0  # of the current day

    def start_day(self, rates: dict[str, float]):
        """A new day with its rates (foreign currency -> rate): its currency result starts with the change of the
        rates on the balances held.
        """
        self.currency_result = 0.0
        for currency, balance in self.foreign_cash.items():
            if currency in self.rates and balance:
                self.currency_result += balance * (rates[currency] - self.rates[currency])
        self.rates = dict(rates)

    def rate(self, currency: str) -> float:
        """Rate of a currency into the base currency on the current day."""
        return 1.0 if currency == self.currency_base else self.rates[currency]

    def book(self, currency: str, amount: float, counted_base: float):
        """Book a cash flow (negative: out) in a currency; counted_base: its base amount counted elsewhere."""
        if currency == self.currency_base:
            self.add_cash(amount)
        elif currency in self.foreign_cash:
            self.foreign_cash[currency] += amount
        else:
            raise ValueError(f'{self.name}: no cash kept in {currency}')
        if self.foreign_cash:  # with the base currency only, no currency result
            self.currency_result += amount * self.rate(currency) - counted_base

    def get_current_cash_balance(self) -> float:
        """Cash held, in the base currency."""
        cash = super().get_current_cash_balance()
        for currency, balance in self.foreign_cash.items():
            if balance:  # a currency not held yet may have no rate yet
                cash += balance * self.rates[currency]
        return cash

    def get_nav(self, current_prices) -> float:
        """Value of the positions plus the cash of every currency."""
        return np.nansum(self.get_dollar_values(current_prices)) + self.get_current_cash_balance()

    def cash_balances(self) -> dict[str, float]:
        """Balance of each currency, in that currency."""
        return {self.currency_base: super().get_current_cash_balance(), **self.foreign_cash}

    def rebalance(self, trades: pd.DataFrame | None = None):
        """Apply the trades of one day (ledger trades: instrument, units, currency, amount, fees, amount_base,
        fees_base): units, trade values and fees in the base currency, cash of each currency.
        """
        self.txn_values = np.zeros(len(self.tickers))
        self.txn_costs = np.zeros(len(self.tickers))
        self.current_units = self.previous_units.copy()
        # by currency: the amounts and the fees of each instrument (summed in the same order as the base values)
        flows: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        columns = ['instrument', 'units', 'currency', 'amount', 'fees', 'amount_base', 'fees_base']
        for instrument, units, currency, amount, fees, amount_base, fees_base in zip(
            *(trades[c] for c in columns), strict=True
        ):
            idx = self.tickers.index(instrument)
            self.current_units[idx] += units
            self.txn_values[idx] += amount_base
            self.txn_costs[idx] += fees_base
            amounts, fees_paid = flows.setdefault(currency, (np.zeros(len(self.tickers)), np.zeros(len(self.tickers))))
            amounts[idx] += amount
            fees_paid[idx] += fees
        for currency, (amounts, fees_paid) in flows.items():
            in_currency = trades['currency'] == currency
            counted = trades.loc[in_currency, 'amount_base'].sum() + trades.loc[in_currency, 'fees_base'].sum()
            self.book(currency, amounts.sum() + fees_paid.sum(), counted)
        self.previous_units = self.current_units.copy()
