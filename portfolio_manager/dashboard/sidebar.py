"""Sidebar and page switching."""

import dash_bootstrap_components as dbc
from dash import Input, Output, State, callback, ctx, html, no_update

from portfolio_manager.analytics.price_updates import UPDATER
from portfolio_manager.config.accounts import Account, default_account, get_account
from portfolio_manager.dashboard.accounts_page import build_content_accounts
from portfolio_manager.dashboard.alerts_page import build_content_alerts
from portfolio_manager.dashboard.common import SIDEBAR_STYLE
from portfolio_manager.dashboard.markets_page import build_content_markets
from portfolio_manager.dashboard.portfolio_page import build_content_portfolio
from portfolio_manager.dashboard.saa_page import build_content_saa

# Sidebar
sidebar = html.Div(
    dbc.Card(
        dbc.CardBody(
            dbc.Row(
                [
                    dbc.ButtonGroup(
                        [
                            dbc.Button('Portfolio', id='button-portfolio'),
                            html.Br(),
                            dbc.Button('Markets', id='button-markets'),
                            html.Br(),
                            dbc.Button('Strategic Asset Allocation', id='button-saa'),
                            html.Br(),
                            dbc.Button('Alerts', id='button-alerts'),
                            html.Br(),
                            dbc.Button('Accounts', id='button-accounts'),
                        ],
                        vertical=True,
                    )
                ],
                align='center',
            )
        ),
        color='dark',
    ),
    style=SIDEBAR_STYLE,
)


# the pages, each in its own container: a page is built at its first visit, then only hidden and shown again (its charts
# are not drawn again), unless what it was built from changed (see page_key)
PAGES = ['portfolio', 'markets', 'saa', 'alerts', 'accounts']
BUTTONS = {'button-portfolio': 'portfolio', 'button-markets': 'markets', 'button-saa': 'saa', 'button-alerts': 'alerts'}
SHOWN, HIDDEN = {}, {'display': 'none'}


def page_containers() -> list[html.Div]:
    """The empty containers of the pages, all hidden."""
    return [html.Div(id=f'page-{page}', style=HIDDEN) for page in PAGES]


def page_key(page: str, account: Account | None, data_version) -> list | None:
    """What a page is built from: the page is built again when it changes (None: built at each visit).
    The Portfolio page redraws itself after an update; the Strategic Asset Allocation, Markets and Alerts pages show
    prices, which the background update stores.
    """
    prices = UPDATER.prices_version
    account_name = account.name if account is not None else None
    return {
        'portfolio': [account_name],
        'saa': [account_name, data_version, prices],
        'markets': [prices],
        'alerts': [prices],
    }.get(page)  # the Accounts page: always built (it adds and connects accounts)


def build_page(page: str, account: Account | None):
    """The layout of a page."""
    if page == 'markets':
        return build_content_markets()
    if page == 'alerts':
        return build_content_alerts()
    if page == 'saa':
        return build_content_saa(account=account)
    if page == 'portfolio':
        return build_content_portfolio(account=account)
    return build_content_accounts()


@callback(
    [Output(f'page-{page}', 'children') for page in PAGES],
    [Output(f'page-{page}', 'style') for page in PAGES],
    Output('store-pages', 'data'),
    Input('button-portfolio', 'n_clicks'),
    Input('button-markets', 'n_clicks'),
    Input('button-saa', 'n_clicks'),
    Input('button-alerts', 'n_clicks'),
    Input('button-accounts', 'n_clicks'),
    State('store-account', 'data'),
    State('store-pages', 'data'),
    State('store-data-version', 'data'),
)
def switch_content(n1, n2, n3, n_alerts, n4, account_name, built, data_version):
    """Show the page of the clicked sidebar button for the remembered account (the Accounts page without accounts,
    and at start-up while the account is not connected): built at its first visit, then kept in the browser and only
    shown again while what it was built from is the same (see page_key). The Accounts page is built at each visit,
    and the others again after it (it can add accounts).
    """
    account = get_account(account_name) or default_account()
    starting = ctx.triggered_id is None
    if account is None or ctx.triggered_id == 'button-accounts' or (starting and account.currency is None):
        shown = 'accounts'
    else:
        shown = BUTTONS.get(ctx.triggered_id, 'portfolio')
    built = dict(built or {})
    key = page_key(shown, account, data_version)
    children = {page: no_update for page in PAGES}
    if shown == 'accounts':  # the other pages built again at their next visit
        children = {page: [] for page in PAGES}
        built = {}
    if key is None or built.get(shown) != key:
        children[shown] = build_page(shown, account)
        if key is not None:
            built[shown] = key
    styles = [SHOWN if page == shown else HIDDEN for page in PAGES]
    return *(children[page] for page in PAGES), *styles, built
