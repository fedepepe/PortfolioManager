"""The saved Degiro records of an account (transactions, statement lines, products, charts) as an account ledger."""

import logging
import re

import numpy as np
import pandas as pd

from portfolio_manager.backtest.adjusted_prices import get_portfolio_adj_prices
from portfolio_manager.brokers.degiro.charts import load_fx_rates, load_portfolio_charts
from portfolio_manager.brokers.degiro.conversions import cash_conversions
from portfolio_manager.brokers.degiro.products import adjust_prod_column_labels, load_portfolio_products
from portfolio_manager.brokers.degiro.transactions import TxHistFields, load_account_movements, load_tx_history
from portfolio_manager.brokers.ledger import CASH_COLUMNS, TRADE_COLUMNS, AccountLedger, CashKind
from portfolio_manager.config.accounts import Account
from portfolio_manager.utils.dates import reset_time
from portfolio_manager.utils.progress import report_step

logger = logging.getLogger(__name__)

# descriptions of the Degiro cash movements (in the language of the account: Italian)
DIVIDEND_PATTERN = 'Dividendo|Cedola'  # dividends, coupons (and their taxes)
FX_PATTERN = 'Credito FX|Prelievo FX'  # currency conversions of the cash account
DEPOSIT_PATTERN = 'Deposito|Prelievo'  # deposits and withdrawals
TRADE_PATTERN = r'^(?:Acquisto|Vendita) \d'  # a trade's line: its quantity (not 'Acquisto Cedola': accrued interest)
SPLIT_PATTERN = 'FRAZIONAMENTO'  # split adjustment: one movement out (old units), one in (new units)
PRODUCT_CHANGE_PATTERN = 'CAMBIO'  # product change: a sale of the old product and a purchase of the new one
# other account costs: the exchange connection fees; in the results as their own column, not an instrument's
OTHER_ACCOUNT_COST_PATTERN = 'Costi di connessione'
# interest on cash (paid or received), and Degiro's former money-market fund holding the cash in its place (its
# valuation and compensation); in the results with the rate moves on the foreign cash (the cash result)
INTEREST_PATTERN = r'Flatex Interest$|^Interesse|Fondo Comune Monetario|Compensazione FCM'
# lines of the statement accounted for elsewhere or not changing the wealth: the trades and their costs (in the
# transactions), the transfers between Degiro and the flatex cash account, flatex interest of zero
ELSEWHERE_PATTERN = (
    rf'{TRADE_PATTERN}|costi di transazione|Cash Sweep|Transfer (?:to|from) your Cash Account'
    r'|Trasferisci (?:sul|dal) tuo conto|Flatex Interest Income|Processed Flatex Withdrawal'
)


def degiro_ledger(account: Account) -> AccountLedger:
    """The ledger of a Degiro account from its saved records (no download)."""
    prices = load_portfolio_charts(account=account)
    tx_hist_df = load_tx_history(account=account)
    movements_df = load_account_movements(account=account)
    warn_unknown_movements(account, movements_df)
    dividends_df = movements_df.loc[movements_df['description'].str.contains(DIVIDEND_PATTERN), :].copy()
    # the currency conversions: those of the trades are in the trades already (they settle in the base currency), but
    # for Degiro's rounding (the trade's foreign line and the conversion's foreign leg); the others (a foreign dividend
    # sold, euros bought for a fee) move cash between the currencies
    fx_lines = movements_df.loc[movements_df['description'].str.contains(FX_PATTERN), :]
    conversions_df, trade_fx_df = cash_conversions(fx_lines, tx_hist_df, account.currency)
    trade_lines = movements_df['description'].str.contains(TRADE_PATTERN) & (
        movements_df['currency'] != account.currency
    )
    roundings_df = trade_roundings(pd.concat([trade_fx_df, movements_df.loc[trade_lines, :]]))
    conversions_df = pd.concat([conversions_df, roundings_df])
    movements_df = movements_df.loc[~movements_df['description'].str.contains(FX_PATTERN), :]
    deposits_df = movements_df.loc[movements_df['description'].str.contains(DEPOSIT_PATTERN), :].copy()
    other_account_costs_df = movements_df.loc[movements_df['description'].str.contains(OTHER_ACCOUNT_COST_PATTERN), :]
    other_account_costs_df = other_account_costs_df.dropna(subset=['change']).copy()
    interest_df = movements_df.loc[movements_df['description'].str.contains(INTEREST_PATTERN), :]
    interest_df = interest_df.dropna(subset=['change']).copy()

    products_df = adjust_prod_column_labels(load_portfolio_products(account=account))
    products_df['symbol'] = products_df['symbol'].fillna(products_df['name'])
    currencies = set(products_df['currency'].to_list() + dividends_df['currency'].to_list())
    for flows in (other_account_costs_df, interest_df, conversions_df):
        currencies |= set(flows['currency'].to_list())
    currencies = sorted(currencies)
    fx_rates = load_fx_rates(
        curr_foreign_lst=[c for c in currencies if c != account.currency], account=account, index=prices.index
    )

    # the instruments: every product traded, also through a product change or a split
    product_ids = list(set(tx_hist_df[TxHistFields.product_id].to_list()))
    tx_hist_df = tx_hist_df.dropna(subset=['order_type_id'])
    # trades and dividends of a product replaced by another one are attributed to the new product, then the
    # trades before a split are converted into post-split units
    for id_old, id_new in product_changes(movements_df).items():
        tx_hist_df[TxHistFields.product_id] = tx_hist_df[TxHistFields.product_id].replace(id_old, id_new)
        dividends_df[TxHistFields.product_id] = dividends_df[TxHistFields.product_id].replace(id_old, id_new)
    adjust_tx_for_splits(tx_hist_df, split_multipliers(movements_df))

    cash = pd.concat(
        [
            _cash_events(dividends_df, CashKind.DIVIDEND),
            _cash_events(deposits_df, CashKind.DEPOSIT),
            _cash_events(other_account_costs_df, CashKind.OTHER_ACCOUNT_COST),
            _cash_events(interest_df, CashKind.INTEREST),
            _cash_events(conversions_df, CashKind.CONVERSION),
        ]
    )
    report_step('Updating Yahoo Finance prices…')
    # adjusted closing prices from Yahoo Finance (or the database when offline), labelled by product id
    adjusted_prices = get_portfolio_adj_prices(account=account).prices
    return AccountLedger(
        trades=_trades(tx_hist_df, account.currency),
        cash=cash,
        instruments=products_df.loc[product_ids, ['symbol', 'currency']],
        prices=prices,
        fx_rates=fx_rates,
        adjusted_prices=adjusted_prices,
        # the cash of every currency of the statement: a foreign dividend stays in its currency until Degiro converts
        # it (the trades settle in the base currency)
        cash_currencies=None,
    )


def trade_units(tx_hist_df: pd.DataFrame) -> np.ndarray:
    """Units of each trade: normally the quantity (quantity x price = total, up to rounding); bonds are quoted in % of
    the nominal, so quantity x price is 100 times the total and the units follow from the total.
    """
    quantity = tx_hist_df[TxHistFields.quantity].to_numpy(dtype=float)
    price = tx_hist_df[TxHistFields.price].to_numpy(dtype=float)
    total = tx_hist_df[TxHistFields.total].to_numpy(dtype=float)
    return np.where(np.isclose(quantity * price, -total, rtol=1e-3), quantity, -total / price)


def _trades(tx_hist_df: pd.DataFrame, base_currency: str) -> pd.DataFrame:
    # the ledger's trades: by time, the day without time; they settle in the base currency (Degiro converts at once)
    amount = tx_hist_df[TxHistFields.total_in_base_currency].to_numpy()
    fees = tx_hist_df[TxHistFields.total_fees_in_base_currency].to_numpy()
    trades = pd.DataFrame(
        {
            'day': [reset_time(ts) for ts in tx_hist_df.index],
            'instrument': tx_hist_df[TxHistFields.product_id].to_list(),
            'units': trade_units(tx_hist_df),
            'currency': base_currency,
            'amount': amount,
            'fees': fees,
            'amount_base': amount,
            'fees_base': fees,
        },
        index=tx_hist_df.index,
    )
    return trades[TRADE_COLUMNS]


def trade_roundings(lines: pd.DataFrame) -> pd.DataFrame:
    """The foreign lines of the trades and of their conversions (by time: value_date, currency, change), netted by
    time and currency: what is left is Degiro's rounding (e.g. a trade of 3297.005 USD: -3297.00 for the trade, +3297.01
    from the conversion), as statement lines.
    """
    net = lines.groupby([lines.index, 'currency']).agg(value_date=('value_date', 'first'), change=('change', 'sum'))
    net['change'] = net['change'].round(2)
    net = net.loc[net['change'] != 0, :].reset_index(level='currency')
    net['product_id'] = np.nan
    return net


def _cash_events(lines: pd.DataFrame, kind: CashKind) -> pd.DataFrame:
    # statement lines as ledger cash events (same index: the booking time)
    events = pd.DataFrame(
        {
            'kind': kind,
            'value_date': lines['value_date'],
            'instrument': lines['product_id'] if kind == CashKind.DIVIDEND else np.nan,
            'currency': lines['currency'],
            'amount': lines['change'],
            'amount_base': np.nan,  # at the market rate of its day
        },
        index=lines.index,
    )
    return events[CASH_COLUMNS]


def split_multipliers(movements_df: pd.DataFrame) -> pd.DataFrame:
    """Unit multiplier of each split, by date (index) and product: e.g. 36 units becoming 900 gives 25."""
    splits_df = movements_df[movements_df['description'].str.contains(SPLIT_PATTERN)].copy()
    splits_df['mult'] = [int(re.search(r'\d+', s).group()) for s in splits_df['description']]
    # the units leaving the account (negative change) multiply, the units entering divide
    splits_df['mult'] = splits_df['mult'].where(splits_df['change'] < 0, 1.0 / splits_df['mult'])
    return splits_df.groupby([splits_df.index.name, 'product_id'])['mult'].prod().reset_index(level=1)


def adjust_tx_for_splits(tx_hist_df: pd.DataFrame, splits_df: pd.DataFrame):
    """Converts the trades before each split into post-split units and prices (in place)."""
    for ts, prod_id, mult in zip(splits_df.index, splits_df['product_id'], splits_df['mult'], strict=True):
        mask = (tx_hist_df.index <= ts) & (tx_hist_df['product_id'] == prod_id)
        tx_hist_df.loc[mask, TxHistFields.quantity] = tx_hist_df.loc[mask, TxHistFields.quantity].mul(mult)
        tx_hist_df.loc[mask, TxHistFields.price] = tx_hist_df.loc[mask, TxHistFields.price].div(mult)


def product_changes(movements_df: pd.DataFrame) -> dict:
    """Old product id -> new product id, from the sale and purchase movements of each product change."""
    changes_df = movements_df[movements_df['description'].str.contains(PRODUCT_CHANGE_PATTERN)].copy()
    changes_df = changes_df.set_index('value_date')
    changes_df['product'] = [re.search(r'\d+(.*?)@', s).group(1) for s in changes_df['description']]
    changes = {}
    for _, change in changes_df.groupby([changes_df.index.name, 'product']):
        id_old = change.loc[change['description'].str.contains('Vendita'), 'product_id'].iloc[0]
        id_new = change.loc[change['description'].str.contains('Acquisto'), 'product_id'].iloc[0]
        changes[id_old] = id_new
    return changes


def warn_unknown_movements(account: Account, movements_df: pd.DataFrame):
    """Log a warning for the statement lines with an amount that no pattern recognizes (e.g. a new kind of fee): the
    backtest leaves them out, so its cash would drift from Degiro's.
    """
    known = '|'.join(
        [
            DIVIDEND_PATTERN,
            FX_PATTERN,
            DEPOSIT_PATTERN,
            SPLIT_PATTERN,
            PRODUCT_CHANGE_PATTERN,
            OTHER_ACCOUNT_COST_PATTERN,
            INTEREST_PATTERN,
            ELSEWHERE_PATTERN,
        ]
    )
    unknown = movements_df[
        ~movements_df['description'].str.contains(known, na=False) & movements_df['change'].fillna(0).ne(0)
    ]
    if unknown.empty:
        return
    totals = unknown.groupby(['description', 'currency'])['change'].sum()
    logger.warning(
        "%s: %d statement lines not recognized, left out of the backtest (its cash will differ from Degiro's): %s",
        account.name,
        len(unknown),
        '; '.join(f'{description} {currency} {amount:,.2f}' for (description, currency), amount in totals.items()),
    )
