"""Data of the Portfolio page."""

import sys
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from portfolio_manager.analytics.countries import OTHER_COUNTRIES, country_region, isin_country
from portfolio_manager.analytics.performance import load_performance_data_benchmark, load_performance_data_portfolio
from portfolio_manager.backtest.workflows import load_backtest_data
from portfolio_manager.brokers.base import broker_adapter
from portfolio_manager.brokers.degiro.products import adjust_prod_column_labels
from portfolio_manager.config.accounts import Account
from portfolio_manager.config.settings import DEFAULT_CORR_DATA_FREQ
from portfolio_manager.market_data.fund_countries import JUSTETF
from portfolio_manager.market_data.justetf import OTHER
from portfolio_manager.optimization.objectives import vol_risk_contr
from portfolio_manager.storage.models import Product
from portfolio_manager.storage.queries import query_etf_classes, query_fund_countries, query_fund_countries_fetches


class AllocationRiskLabels:
    """Labels of the allocation and risk contribution table."""

    ALLOCATION = 'Allocation'
    RISK_CONTRIB = 'Risk contrib.'
    NAME = Product.name.name
    SYMBOL = Product.symbol.name
    ISIN = Product.isin.name


# tables of the portfolio backtest shown by the Portfolio page (the others are not loaded)
PORTFOLIO_PAGE_FIELDS = ['cum_time_weighted_return', 'effective_weights', 'close_adj']

UNKNOWN = 'Unknown'  # the class or region of an instrument that is not known
CASH = 'Cash'
# asset class of the products that are not classified ETFs, by product type (BrokerAdapter.instruments)
PRODUCT_TYPE_CLASSES = {'STOCK': 'Equity', 'BOND': 'Fixed Income'}
# the product types held directly whose country is the issuer's, from the ISIN
DIRECT_PRODUCT_TYPES = set(PRODUCT_TYPE_CLASSES)
TOP_COUNTRIES = 20  # countries shown by the geography allocation, the others grouped as Other countries
GROUPED_NAMES = 6  # countries named in the description of the Other countries slice
# the longest country names, shortened in the legend of the countries (two narrow columns)
SHORT_COUNTRY_NAMES = {'United States': 'USA', 'United Kingdom': 'UK', 'United Arab Emirates': 'UAE'}


def classify_holdings(holdings: pd.DataFrame, product_types: pd.Series) -> pd.DataFrame:
    """Asset class and product type of each instrument held (holdings: weight, symbol, isin by product): a classified
    ETF has the class of the ETF classification; a bond or stock held directly gets its class from its product type;
    anything else is Unknown.
    """
    classes = query_etf_classes(holdings['isin'].dropna().to_list())
    rows = []
    for product, row in holdings.iterrows():
        isin, product_type = row['isin'], product_types.get(product)
        if isinstance(isin, str) and isin in classes.index:
            asset_class = classes.at[isin, 'asset_class'] or UNKNOWN
        else:
            asset_class = PRODUCT_TYPE_CLASSES.get(product_type, UNKNOWN)
        rows.append((product, row['weight'], row['symbol'], isin, product_type, asset_class))
    columns = ['product', 'weight', 'symbol', 'isin', 'product_type', 'asset_class']
    return pd.DataFrame(rows, columns=columns).set_index('product')


def holdings_by_country(holdings: pd.DataFrame, fund_countries: pd.DataFrame) -> pd.DataFrame:
    """The weight of each instrument held spread over the countries it invests in (columns weight, symbol, country,
    region): a fund's, from the countries of its holdings (fund_countries: isin, country, weight), the part whose
    country is not known (Other: the part justETF does not list) as Unknown; a bond's or stock's, from its ISIN;
    Unknown if not known.
    """
    funds = {
        isin: list(zip(rows['country'], rows['weight'], strict=True)) for isin, rows in fund_countries.groupby('isin')
    }
    rows = []
    for _, holding in holdings.iterrows():
        isin = holding['isin']
        if isin in funds:
            rows += [
                (holding['weight'] * weight, holding['symbol'], UNKNOWN if country == OTHER else country)
                for country, weight in funds[isin]
            ]
        else:
            country = isin_country(isin) if holding['product_type'] in DIRECT_PRODUCT_TYPES else None
            rows.append((holding['weight'], holding['symbol'], country or UNKNOWN))
    table = pd.DataFrame(rows, columns=['weight', 'symbol', 'country'])
    table['region'] = [UNKNOWN if c == UNKNOWN else country_region(c) for c in table['country']]
    return table


def _joined(names: pd.Series) -> str:
    return ', '.join(dict.fromkeys(name for name in names if isinstance(name, str)))


def breakdown(
    holdings: pd.DataFrame, column: str, cash: float = 0.0, last: tuple[str, ...] = (UNKNOWN,)
) -> pd.DataFrame:
    """Weights by asset class, country or region (column) with the symbols of each: the largest first, then the cash
    if given (otherwise the weights are those of the invested part), the last ones (Unknown) at the end.
    """
    grouped = holdings.groupby(column).agg(weight=('weight', 'sum'), symbols=('symbol', _joined))
    known = grouped.drop(list(last), errors='ignore').sort_values('weight', ascending=False)
    parts = [known]
    if cash > 0:
        parts.append(pd.DataFrame({'weight': [cash], 'symbols': [CASH]}, index=[CASH]))
    parts += [grouped.loc[[label]] for label in last if label in grouped.index]
    table = pd.concat(parts)
    if cash <= 0:
        table['weight'] = table['weight'] / table['weight'].sum()
    return table


def group_smallest(table: pd.DataFrame, top: int = TOP_COUNTRIES) -> pd.DataFrame:
    """The largest countries of a breakdown (top), the others grouped as Other countries (described by the names of the
    countries it groups); Unknown stays last.
    """
    listed = [c for c in table.index if c != UNKNOWN]
    grouped = listed[top:]
    if not grouped:
        return table
    names = grouped[:GROUPED_NAMES]
    if len(grouped) > GROUPED_NAMES:
        names.append(f'{len(grouped) - GROUPED_NAMES} more')
    other = pd.DataFrame({'weight': [table.loc[grouped, 'weight'].sum()]}, index=[OTHER_COUNTRIES]).assign(
        symbols=', '.join(names)
    )
    unknown = table.loc[[UNKNOWN]] if UNKNOWN in table.index else table.iloc[:0]
    return pd.concat([table.loc[listed[:top]], other, unknown])


@dataclass(frozen=True)
class Geography:
    """The geography allocation of the invested part: by country (the largest, see group_smallest) and by region; the
    sources of the funds' countries (their issuers, justETF) and the dates of the holdings they are computed from.
    """

    countries: pd.DataFrame
    regions: pd.DataFrame
    holdings_dates: list[date]
    sources: list[str]


def geography(holdings: pd.DataFrame) -> Geography:
    """The geography allocation of the instruments held (see classify_holdings), from the stored countries of the
    funds (market_data.fund_countries): read at each call, so that newly fetched countries are shown.
    """
    isins = holdings['isin'].dropna().to_list()
    fund_countries = query_fund_countries(isins)
    fetches = query_fund_countries_fetches(fund_countries['isin'].unique().tolist())
    by_country = holdings_by_country(holdings, fund_countries)
    return Geography(
        countries=group_smallest(breakdown(by_country, 'country')).rename(index=SHORT_COUNTRY_NAMES),
        regions=breakdown(by_country, 'region', last=(OTHER_COUNTRIES, UNKNOWN)),
        holdings_dates=sorted(d.date() for d in fetches['holdings_date'].dropna()),
        sources=sorted(set(fetches['source'].dropna()), key=lambda s: (s == JUSTETF, s.lower())),
    )


# read-only view of the saved data of a portfolio, shared through dashboard.data_service: do not modify
class PortfolioData:
    """Backtest, performance and products of an account, as shown on the Portfolio page."""

    def __init__(self, account: Account):
        self.account = account
        self.hist_data = load_backtest_data(name=self.account.name, fields=PORTFOLIO_PAGE_FIELDS)
        self.perf_dct = load_performance_data_portfolio(account=self.account)
        self.perf_bm_dct = load_performance_data_benchmark(account=self.account)
        self.prod_df = adjust_prod_column_labels(broker_adapter(self.account).instruments(self.account))
        self.returns_adj_weekly_df = self.hist_data.close_adj.resample(DEFAULT_CORR_DATA_FREQ).last().pct_change()
        self.alloc_risk_df = self.get_alloc_risk()
        held = self.alloc_risk_df.drop(CASH, errors='ignore')
        holdings = pd.DataFrame(
            {
                'weight': held[AllocationRiskLabels.ALLOCATION].astype(float),
                'symbol': held[AllocationRiskLabels.SYMBOL],
                'isin': held[AllocationRiskLabels.ISIN],
            }
        )
        self.holdings_df = classify_holdings(holdings, self.prod_df[Product.product_type.name])
        cash = self.alloc_risk_df[AllocationRiskLabels.ALLOCATION].get(CASH, 0.0)
        self.asset_classes_df = breakdown(self.holdings_df, 'asset_class', cash=float(cash))

    def get_alloc_risk(self) -> pd.DataFrame:
        """Latest weights and contributions to the portfolio risk of each instrument."""
        weights_last = self.hist_data.effective_weights.T.iloc[:, -1].rename(AllocationRiskLabels.ALLOCATION)
        risk_contrib = vol_risk_contr(
            w=self.hist_data.effective_weights.drop('Cash', axis=1).iloc[-1, :].values,
            cov_mat=self.returns_adj_weekly_df.cov().values,
        )
        risk_contrib = pd.DataFrame(
            np.append(risk_contrib, 0.0),
            columns=[AllocationRiskLabels.RISK_CONTRIB],
            index=self.hist_data.effective_weights.columns,
        )
        alloc_risk_df = pd.concat(
            [weights_last, risk_contrib, self.prod_df[[Product.name.name, Product.symbol.name, Product.isin.name]]],
            axis=1,
        )
        alloc_risk_df = alloc_risk_df.sort_values(by=AllocationRiskLabels.ALLOCATION, ascending=False)
        row_cash = alloc_risk_df.iloc[alloc_risk_df.index == 'Cash', :].fillna('Cash')
        alloc_risk_df = alloc_risk_df.drop('Cash', axis=0)
        alloc_risk_df = alloc_risk_df[alloc_risk_df[AllocationRiskLabels.ALLOCATION] > sys.float_info.epsilon]
        return pd.concat([alloc_risk_df, row_cash])
