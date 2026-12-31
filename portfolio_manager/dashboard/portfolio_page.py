"""Portfolio page: layout, figures and callbacks."""

import logging
import time

import dash_bootstrap_components as dbc
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output, State, callback, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate

from portfolio_manager.analytics.countries import OTHER_COUNTRIES
from portfolio_manager.analytics.instruments import prices_to_base_curr
from portfolio_manager.analytics.metrics import PerfDataTabs
from portfolio_manager.analytics.price_updates import user_download
from portfolio_manager.backtest.portfolio import PortfolioBacktestData
from portfolio_manager.config.accounts import Account, get_account, list_accounts
from portfolio_manager.dashboard.common import (
    ALL_WINDOW,
    LAYOUT_TEMPLATE,
    WINDOW_HEADER_MARGIN,
    card_wrapper,
    compute_corr_mat,
    follow_account,
    get_fig_cum_returns,
    get_fig_empty,
    in_window,
    legend_inside,
    loading_wrapper,
    metrics_table,
    returns_from_start,
    title_id,
    window_choice,
    window_id,
    windowed_graph,
    with_picked_option,
    with_ui_revision,
    with_window_return,
)
from portfolio_manager.dashboard.data_service import (
    available_update,
    get_benchmark_data,
    get_portfolio_data,
    last_update_text,
    missing_data,
    update_account,
)
from portfolio_manager.dashboard.portfolio_data import UNKNOWN, AllocationRiskLabels, PortfolioData, geography
from portfolio_manager.market_data.history import (
    listing_currencies,
    load_adjusted_closes,
    load_quoted_closes,
    refresh_history,
)
from portfolio_manager.market_data.live import live_price
from portfolio_manager.market_data.yahoo import is_yahoo_reachable
from portfolio_manager.storage.queries import query_yahoo_instruments, search_yahoo_finance_instruments
from portfolio_manager.utils.logs import hide_secrets
from portfolio_manager.utils.progress import current_step

logger = logging.getLogger(__name__)

NO_DATA_HINT = "press Update (downloads the broker's data, a few minutes)"
UPDATE_COLOR = 'primary'  # Update button: nothing new to download
UPDATE_AVAILABLE_COLOR = 'warning'  # Update button: the prices of a later trading day are final
UPDATE_STATUS_REFRESH = 60_000  # milliseconds between two refreshes of Update and of the time of the last update
UPDATE_STEP_REFRESH = 1_000  # milliseconds between two readings of the step of a running update
# legend of the pie charts on their right: the pie keeps its size whatever the length of the legend; as tall as the pie
# at most (it scrolls beyond: 12 rows fit)
PIE_LEGEND = dict(orientation='v', x=1.02, xanchor='left', y=0.5, yanchor='middle')
PIE_LEGEND_ROWS = 12  # entries a legend shows in one column (more scroll): a longer one in columns
# in as many columns as fit (two to three), with the font of the other legends
TWO_COLUMN_PIE_LEGEND = dict(PIE_LEGEND, orientation='h', entrywidth=100, itemwidth=30)
# narrow sides (the legend's grows to fit it), and a plot area 245 pixels high (of 450): every pie as large as the
# height allows, the same in every card of a row (a pie limited by the width of its card would be smaller)
PIE_MARGIN = dict(l=20, r=20, t=110, b=95)
PIE_TEXT_MIN = 10  # font size of the labels of the slices: those that do not fit inside theirs are hidden


def pie_layout(title: str, legend: dict = PIE_LEGEND, **kwargs) -> go.Layout:
    """Layout of the pies of the page: the same margins, and the labels inside the slices (hidden where they do not fit:
    a label outside would shrink the pie), so that the pies of a row have the same size whatever their labels.
    """
    return go.Layout(
        title=dict(text=title),
        legend=legend,
        template=LAYOUT_TEMPLATE,
        margin=PIE_MARGIN,
        uniformtext=dict(minsize=PIE_TEXT_MIN, mode='hide'),
        **kwargs,
    )


# DASHBOARD
def figure_card(graph_id: str, position: str, windows: bool = False, fill: bool = False) -> html.Div:
    """A figure in its card, at its place in the grid of the page (position: its class in assets/portfolio.css); with
    windows, the buttons of its time windows above it; filling, the chart as tall as its card (its height set by the
    page's styles: .pf-fill).
    """
    if windows:
        card = card_wrapper(windowed_graph(graph_id, fill=fill))
    else:
        graph = dcc.Graph(id=graph_id, figure=get_fig_empty(), responsive=True if fill else 'auto')
        card = loading_wrapper(card_wrapper(graph))
    return html.Div(card, className=f'pf-card {position}')


def geography_card() -> html.Div:
    """The geography pie in its card, with the switch between its countries and its regions in the card's bottom right
    corner (next to the footnote: the card keeps the height of the other pies).
    """
    graph = dcc.Graph(id='fig_geography', figure=get_fig_empty(), responsive='auto')
    switch = dbc.Switch(id='geography-regions', label='Regions', value=False, className='pf-geo-switch mb-0')
    return html.Div(card_wrapper([loading_wrapper(graph), switch]), className='pf-card pf-geo')


def build_content_portfolio(account: Account):
    """Layout only: the figures are filled by the render callbacks, which also run when the page is loaded."""
    return html.Div(
        dbc.Card(
            [
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                dcc.Dropdown(
                                    [acc.name for acc in list_accounts()],
                                    account.name,
                                    id='dropdown-portfolio',
                                    clearable=False,
                                )
                            ],
                            style={'width': '15%'},
                        ),
                        dbc.Col(
                            [dbc.Button('Update', id='button-update', className='me-2', n_clicks=0)],
                            style={'width': '10%'},
                        ),
                        dbc.Col(
                            [
                                # the time of the last update; during an update, its current step
                                html.Div(id='update-status', className='d-flex align-items-center'),
                                dcc.Interval(id='update-status-refresh', interval=UPDATE_STATUS_REFRESH),
                                dcc.Interval(id='update-step-refresh', interval=UPDATE_STEP_REFRESH, disabled=True),
                            ],
                            style={'width': '10%'},
                        ),
                        dbc.Col([], style={'width': '10%'}),
                    ],
                    align='center',
                ),
                html.Div(id='portfolio-message'),
                # the figures, hidden while the account has no data
                html.Div(
                    id='portfolio-figures',
                    # two cards per row, four on wide screens (assets/portfolio.css)
                    className='pf-grid',
                    children=[
                        figure_card('fig_navs', 'pf-nav pf-fill', windows=True, fill=True),
                        html.Div(
                            loading_wrapper(card_wrapper(html.Div(id='table_perf'))), className='pf-card pf-metrics'
                        ),
                        figure_card('fig_comp', 'pf-alloc'),
                        figure_card('fig_risk_contrib', 'pf-risk'),
                        figure_card('fig_asset_classes', 'pf-classes'),
                        geography_card(),
                        figure_card('fig_corr', 'pf-corr pf-fill', fill=True),
                        html.Div(
                            card_wrapper(
                                [
                                    html.Div(
                                        [
                                            # options are filled while typing from the instruments in the database
                                            dcc.Dropdown(
                                                id='dropdown_instr',
                                                options=[],
                                                placeholder='Enter ticker, ISIN or name...',
                                                searchable=True,
                                                clearable=True,
                                                style={'flex': '1 1 40rem', 'minWidth': '12rem', 'maxWidth': '40rem'},
                                            ),
                                            # on: the closes adjusted for distributions; off: as quoted
                                            dbc.Switch(
                                                id='instr-adjusted',
                                                label='Adjusted for distributions',
                                                value=True,
                                                className='mb-0 ms-4 text-nowrap',
                                            ),
                                        ],
                                        className='d-flex align-items-center',
                                    ),
                                    windowed_graph('fig_instr_adj_close', get_fig_instr_adj_close()),
                                ]
                            ),
                            className='pf-card pf-search',
                        ),
                    ],
                ),
            ],
            body=True,
            color='dark',
        ),
    )


# CUMULATIVE TIME-WEIGHTED RETURN LINE PLOT
def get_fig_cum_time_weighted_returns(
    pf_data: PortfolioData, bm_data: PortfolioBacktestData, window: str = ALL_WINDOW
) -> go.Figure:
    """Cumulative time-weighted return of the portfolio (without the effect of deposits and withdrawals) and of its
    benchmark over the time window, from 0% on its first day; the legend with the return over the window.
    """
    levels = {
        'Portfolio': pf_data.hist_data.cum_time_weighted_return.add(1.0),
        'Benchmark': bm_data.cum_time_weighted_return.add(1.0),
    }
    return get_fig_cum_returns(levels, window).update_xaxes(title_text='Date')


# PORTFOLIO ALLOCATION PIE CHART
def get_fig_allocation(pf_data: PortfolioData) -> go.Figure:
    """Latest weights of the instruments and cash."""
    return go.Figure(
        data=[
            go.Pie(
                labels=pf_data.alloc_risk_df[AllocationRiskLabels.SYMBOL],
                values=pf_data.alloc_risk_df[AllocationRiskLabels.ALLOCATION],
                customdata=pf_data.alloc_risk_df[[AllocationRiskLabels.NAME]],
                hovertemplate='%{customdata[0]}<br>%{value:.2%}<br><extra></extra>',
                direction='clockwise',
                hole=0.4,
                sort=False,
                textposition='inside',
            )
        ],
        layout=pie_layout('Portfolio allocation'),
    )


# ASSET CORRELATION MATRIX HEATMAP
CORR_TOP_MARGIN = 70  # pixels above the matrix, for the title
CORR_BOTTOM_MARGIN = 20  # under it, grown to fit the symbols (automargin)
CORR_LABEL_GAP = 7  # pixels added between the matrix and the symbols at its left


def get_fig_corr(pf_data: PortfolioData) -> go.Figure:
    """Correlation matrix of the weekly returns of the instruments."""
    corr_df = compute_corr_mat(pf_data.returns_adj_weekly_df)
    col_name_dct = dict(pf_data.prod_df['symbol'])
    labels = corr_df.rename(columns=col_name_dct).columns.to_list()
    return go.Figure(
        data=[
            go.Heatmap(
                z=corr_df.values,
                x=labels,
                y=list(reversed(labels)),
                colorscale='RdBu_r',
                zmin=-1,
                zmax=1,
                xgap=1,
                ygap=1,
                hoverongaps=False,
            )
        ],
        layout=go.Layout(
            title=dict(text='Asset correlation matrix'),
            # the symbols under the matrix, next to its filled lower triangle (clear of the title); horizontal, or
            # upright when they do not fit
            margin=dict(t=CORR_TOP_MARGIN, b=CORR_BOTTOM_MARGIN),
            template=LAYOUT_TEMPLATE,
            xaxis=dict(side='bottom', scaleanchor='y', constrain='domain', automargin=True, autotickangles=[0, 90]),
            # the symbols at the matrix's left as far from it as those under it (Plotly sets them closer)
            yaxis=dict(scaleanchor='x', constrain='domain', ticklabelstandoff=CORR_LABEL_GAP),
        ),
    )


# RISK ALLOCATION PIE CHART
def get_fig_risk_contrib(pf_data: PortfolioData) -> go.Figure:
    """Contribution of each instrument to the portfolio risk."""
    return go.Figure(
        data=[
            go.Pie(
                labels=pf_data.alloc_risk_df[AllocationRiskLabels.SYMBOL],
                values=pf_data.alloc_risk_df[AllocationRiskLabels.RISK_CONTRIB],
                customdata=pf_data.alloc_risk_df[[AllocationRiskLabels.NAME]],
                hovertemplate='%{customdata[0]}<br>%{value:.2%}<br><extra></extra>',
                direction='clockwise',
                hole=0.4,
                sort=False,
                textposition='inside',
            )
        ],
        layout=pie_layout('Risk allocation'),
    )


# GEOGRAPHY AND ASSET CLASSES PIE CHARTS
UNKNOWN_COLOR = '#7f7f7f'  # the Unknown slice, grey
OTHER_COUNTRIES_COLOR = '#4b5563'  # the Other countries slice, dark grey (the palette's colors are for the countries)
# colors of the slices: Plotly's ten, then ten lighter ones (Pastel without its grey), for the countries
BREAKDOWN_PALETTE = px.colors.qualitative.Plotly + px.colors.qualitative.Pastel[:10]


GEOGRAPHY_FOOTNOTE = 'Breakdown of the invested part only'


def geography_footnote(holdings_dates: list, sources: list[str]) -> str:
    """The footnote of the geography pie: where the countries of the funds come from and the months of their holdings,
    if any.
    """
    if not holdings_dates:
        return GEOGRAPHY_FOOTNOTE
    first, last = holdings_dates[0], holdings_dates[-1]
    if (first.year, first.month) == (last.year, last.month):
        months = f'{last:%b %Y}'
    elif first.year == last.year:
        months = f'{first:%b}–{last:%b %Y}'
    else:
        months = f'{first:%b %Y}–{last:%b %Y}'
    return f'{GEOGRAPHY_FOOTNOTE}<br>Fund countries: {", ".join(sources)}<br>Holdings of {months}'


def get_fig_breakdown(table: pd.DataFrame, title: str, footnote: str | None = None) -> go.Figure:
    """Weights by region or asset class (see portfolio_data.breakdown), with the instruments of each slice; the
    footnote, if any, in the bottom margin of the chart (the card keeps the height of the others).
    """
    fixed = {UNKNOWN: UNKNOWN_COLOR, OTHER_COUNTRIES: OTHER_COUNTRIES_COLOR}
    colors = [fixed.get(label, BREAKDOWN_PALETTE[n % len(BREAKDOWN_PALETTE)]) for n, label in enumerate(table.index)]
    return go.Figure(
        data=[
            go.Pie(
                labels=table.index,
                values=table['weight'],
                customdata=table[['symbols']],
                hovertemplate='%{label}<br>%{value:.2%}<br>%{customdata[0]}<extra></extra>',
                marker=dict(colors=colors),
                direction='clockwise',
                hole=0.4,
                sort=False,
                textposition='inside',
            )
        ],
        layout=pie_layout(
            title,
            legend=TWO_COLUMN_PIE_LEGEND if len(table) > PIE_LEGEND_ROWS else PIE_LEGEND,
            annotations=[
                dict(
                    text=footnote,
                    xref='paper',
                    yref='paper',
                    x=0,
                    y=0,
                    xanchor='left',
                    yanchor='top',
                    align='left',  # its lines (a text of several lines is centered by default)
                    yshift=-20,
                    showarrow=False,
                    font=dict(size=12, color='rgba(242, 245, 250, 0.6)'),
                )
            ]
            if footnote
            else [],
        ),
    )


# PERFORMANCE METRICS TABLE
def get_table_perf(pf_data: PortfolioData) -> html.Table:
    """Performance metrics of the portfolio and of its benchmark."""
    return metrics_table(
        {
            'Portfolio': pf_data.perf_dct[PerfDataTabs.RISK_METRICS],
            'Benchmark': pf_data.perf_bm_dct[PerfDataTabs.RISK_METRICS],
        },
        currency=pf_data.account.currency,
    )


# INSTRUMENT ADJUSTED CLOSE
def get_fig_instr_adj_close(adjusted: bool = True) -> go.Figure:
    """Empty chart of the instrument search (its title, the instrument or a message, is above it: windowed_graph), its
    prices adjusted for distributions or as quoted.
    """
    return go.Figure(
        layout=go.Layout(
            xaxis_title=dict(text='Date'),
            yaxis_title=dict(text='Adjusted Closing Price' if adjusted else 'Closing Price (as quoted)'),
            template=LAYOUT_TEMPLATE,
            margin=dict(t=WINDOW_HEADER_MARGIN),
        )
    )


# remember the selected account in the browser (shared with the other pages)
@callback(
    Output('store-account', 'data', allow_duplicate=True),
    Output('store-pages', 'data', allow_duplicate=True),
    Input('dropdown-portfolio', 'value'),
    State('store-pages', 'data'),
    prevent_initial_call=True,
)
def select_account(account_name: str, built: dict | None) -> tuple[str, dict]:
    """Remember the account selected on the Portfolio page (the page kept in the browser shows it)."""
    return account_name, follow_account(built, 'portfolio', account_name)


# draw the cumulative returns over the selected window (also when the page is loaded and after an update)
@callback(
    Output('fig_navs', 'figure'),
    Output(window_id('fig_navs'), 'options'),
    Output(window_id('fig_navs'), 'value'),
    Input('dropdown-portfolio', 'value'),
    Input('store-data-version', 'data'),
    Input(window_id('fig_navs'), 'value'),
)
def render_cum_returns(account_name: str, data_version, window: str | None) -> tuple:
    """The cumulative returns of the portfolio and its benchmark over the window, its buttons the windows the
    portfolio's history covers (All if it does not cover the selected one); empty without data.
    """
    account = get_account(account_name)
    if missing_data(account, NO_DATA_HINT) is not None:
        return get_fig_empty(), [], no_update
    pf_data = get_portfolio_data(account)
    shown, options, value = window_choice(window, pf_data.hist_data.cum_time_weighted_return.dropna().index)
    fig = get_fig_cum_time_weighted_returns(pf_data, get_benchmark_data(account), shown)
    return with_ui_revision(fig, account_name, shown), options, value


# draw the other portfolio figures (also when the page is loaded and after an update)
@callback(
    Output('fig_comp', 'figure'),
    Output('fig_corr', 'figure'),
    Output('fig_risk_contrib', 'figure'),
    Output('fig_asset_classes', 'figure'),
    Output('table_perf', 'children'),
    Output('portfolio-message', 'children'),
    Output('portfolio-figures', 'style'),
    Output('button-update', 'disabled'),
    Output('button-update', 'color'),
    Output('button-update', 'title'),
    Output('update-status', 'children'),
    Input('dropdown-portfolio', 'value'),
    Input('store-data-version', 'data'),
)
def render_portfolio(account_name: str, data_version) -> tuple:
    """Draw the figures of the Portfolio page from the saved data of the account; without data, a message instead
    (Update is disabled until the account is connected). Update is orange when the prices of a trading day became
    final after the last update; next to it, when the selected account was last updated.
    """
    account = get_account(account_name)
    missing = missing_data(account, NO_DATA_HINT)
    if missing is not None:
        not_connected = account is None or account.currency is None
        return (
            *([get_fig_empty()] * 4),
            None,
            dbc.Alert(missing, color='info', className='mt-4'),
            {'display': 'none'},
            not_connected,
            UPDATE_COLOR,
            None,
            '',
        )
    pf_data = get_portfolio_data(account)
    figs = (
        get_fig_allocation(pf_data),
        get_fig_corr(pf_data),
        get_fig_risk_contrib(pf_data),
        get_fig_breakdown(pf_data.asset_classes_df, 'Asset class allocation'),
    )
    figs = (with_ui_revision(fig, account_name) for fig in figs)
    return *figs, get_table_perf(pf_data), None, {}, False, *update_status(account)


# draw the geography pie, by country or by region (the switch in its card)
@callback(
    Output('fig_geography', 'figure'),
    Input('dropdown-portfolio', 'value'),
    Input('store-data-version', 'data'),
    Input('geography-regions', 'value'),
)
def render_geography(account_name: str, data_version, regions: bool) -> go.Figure:
    """The geography allocation of the invested part of the account, by country (the largest) or by region; the
    countries of the funds read again at each drawing (the background update fetches them).
    """
    account = get_account(account_name)
    if missing_data(account, NO_DATA_HINT) is not None:
        return get_fig_empty()
    geo = geography(get_portfolio_data(account).holdings_df)
    fig = get_fig_breakdown(
        geo.regions if regions else geo.countries,
        'Geography allocation',
        geography_footnote(geo.holdings_dates, geo.sources),
    )
    return with_ui_revision(fig, account_name, 'regions' if regions else 'countries')


def update_status(account: Account) -> tuple[str, str, str]:
    """The color and the tooltip of Update (orange when the prices of a trading day became final after the last
    update), and when the account was last updated.
    """
    hint = available_update(account)
    return UPDATE_AVAILABLE_COLOR if hint else UPDATE_COLOR, hint or 'Up to date', last_update_text(account)


# refresh Update and the time of the last update while the page stays open: "today" becomes the day of the update
# after midnight, and Update turns orange when the prices of a new trading day become final
@callback(
    Output('button-update', 'color', allow_duplicate=True),
    Output('button-update', 'title', allow_duplicate=True),
    Output('update-status', 'children', allow_duplicate=True),
    Input('update-status-refresh', 'n_intervals'),
    State('dropdown-portfolio', 'value'),
    State('button-update', 'color'),
    State('button-update', 'title'),
    State('update-status', 'children'),
    State('button-update', 'disabled'),
    prevent_initial_call=True,
)
def refresh_update_status(_, account_name: str, color: str, title: str, label, updating: bool) -> tuple[str, str, str]:
    """Refresh Update and the time of the last update (see update_status), only when they changed; not without
    saved data, nor while an update runs (its steps are shown) or a failed one is shown.
    """
    account = get_account(account_name)
    if account is None or missing_data(account, NO_DATA_HINT) is not None or updating or not isinstance(label, str):
        raise PreventUpdate
    status = update_status(account)
    if status == (color, title, label):
        raise PreventUpdate
    return status


# update the data of the selected account; the new data version triggers the redraw of the figures
@callback(
    Output('store-data-version', 'data'),
    Output('update-status', 'children', allow_duplicate=True),
    Input('button-update', 'n_clicks'),
    State('dropdown-portfolio', 'value'),
    prevent_initial_call=True,
    running=[
        (Output('button-update', 'disabled'), True, False),  # no second click while it runs
        (Output('update-step-refresh', 'disabled'), False, True),  # its steps shown while it runs
    ],
)
def run_update(n_clicks, account_name: str) -> tuple:
    """Update the data of the account (Update button, disabled while the update runs, its current step shown next to
    it); the new data version redraws the figures and the time of the update. A failure is shown next to the button
    instead (until the page is redrawn).
    """
    # Dash also calls this when the page is built (prevent_initial_call does not apply, since
    # store-data-version is outside the page): update only on an actual click
    if not n_clicks:
        raise PreventUpdate
    try:
        with user_download():
            update_account(get_account(account_name))
    except Exception as e:  # any download or computation problem: shown next to the button, details in the log
        logger.exception('Update of %s failed', account_name)
        return no_update, html.Span(f'Not updated: {hide_secrets(str(e))}', className='text-danger')
    return time.time(), no_update


# the step of the running update next to Update, with a spinner (read only while the update runs)
@callback(
    Output('update-status', 'children', allow_duplicate=True),
    Input('update-step-refresh', 'n_intervals'),
    State('update-status', 'children'),
    prevent_initial_call=True,
)
def show_update_step(_, shown) -> list:
    """The step of the running update (utils.progress), only when it changed."""
    step = current_step()
    if step is None or (isinstance(shown, list) and shown[-1] == step):
        raise PreventUpdate
    return [dbc.Spinner(size='sm', spinner_class_name='me-2'), step]


# list the instruments matching the typed text as "{ticker} - {name}" (database only, no download)
@callback(
    Output('dropdown_instr', 'options'),
    Input('dropdown_instr', 'search_value'),
    State('dropdown_instr', 'value'),
    State('dropdown_instr', 'options'),
    prevent_initial_call=True,
)
def search_instruments(search_value: str | None, value: str | None, options: list | None) -> list:
    """List the instruments matching the typed text as "{ticker} - {name}"."""
    if not search_value or not search_value.strip():
        raise PreventUpdate  # keep the current options, so that the selected instrument stays displayed
    results_df = search_yahoo_finance_instruments(text=search_value)
    new_options = [
        {
            'label': f'{r.ticker} - {r.name}' if isinstance(r.name, str) and r.name else r.ticker,
            'value': r.ticker,
            # the dropdown also filters the options while typing: let it match what the search matched (the typed
            # text too, for the listings found by a Degiro symbol, e.g. VWRD.L for VWRL)
            'search': ' '.join(str(v) for v in (search_value, r.ticker, r.isin, r.name) if isinstance(v, str)),
        }
        for r in results_df.itertuples()
    ]
    return with_picked_option(new_options, value, options)


# update instrument chart with the selected instrument
@callback(
    Output('fig_instr_adj_close', 'figure'),
    Output(title_id('fig_instr_adj_close'), 'children'),
    Output(window_id('fig_instr_adj_close'), 'options'),
    Output(window_id('fig_instr_adj_close'), 'value'),
    Input('dropdown_instr', 'value'),
    Input(window_id('fig_instr_adj_close'), 'value'),
    Input('instr-adjusted', 'value'),
    State('dropdown-portfolio', 'value'),
    prevent_initial_call=True,
)
def update_instr_adj_close_fig(
    ticker: str | None, window: str | None, adjusted: bool | None, account_name: str
) -> tuple:
    """Chart of the prices of the instrument picked in the search over the window, adjusted for distributions or as
    quoted (the switch next to the search), in its currency and in the account's (an exchange rate in its own
    currency only), ending with today's live price during its session (never stored), the legend with the return over
    the window, and its title (the instrument, or why there is no chart); its history and live price are downloaded
    when it is picked (not when the window or the switch changes: the live price downloaded then is reused for a
    while).
    """
    adjusted = adjusted is not False  # adjusted unless switched off
    if not ticker:  # cleared selection
        return get_fig_instr_adj_close(adjusted), '', [], no_update
    account = get_account(account_name)
    instruments = query_yahoo_instruments([ticker])
    if instruments.empty:
        return get_fig_instr_adj_close(adjusted), f'No instrument found for "{ticker}"', [], no_update
    info = instruments.loc[ticker]
    name = next((n for n in (info['name_long'], info['name_short']) if isinstance(n, str) and n), ticker)
    currency = listing_currencies([ticker]).get(ticker, info['currency'])  # corrected if Yahoo reports a wrong one
    # bring the stored history of the selected listing up to date (the whole history the first time), and get its
    # live price
    fx = ticker.endswith('=X')  # an exchange rate: in its own currency only (in the account's it means nothing)
    currencies = [currency] if fx else list(dict.fromkeys([currency, account.currency]))
    live = live_price(ticker, currencies, download=False)  # the one downloaded at the pick, if recent
    if ctx.triggered_id == 'dropdown_instr' and is_yahoo_reachable():
        try:
            with user_download():
                refresh_history(ticker)
                live = live_price(ticker, currencies)
        except Exception as e:  # any download problem: the stored history is shown
            logger.warning('Yahoo Finance download failed for %s: %s', ticker, e)
    df = load_adjusted_closes([ticker]) if adjusted else load_quoted_closes([ticker])
    if df.empty:
        return get_fig_instr_adj_close(adjusted), f'No price history found for {name} ({ticker})', [], no_update
    df_base = pd.DataFrame() if fx else prices_to_base_curr(account=account, price_df=df, curr_info=[currency])
    prices = df.iloc[:, 0].dropna()
    shown, options, value = window_choice(window, prices.index)
    fig = get_fig_instr_adj_close(adjusted).update_layout(showlegend=True)
    series = [(prices, currency)]
    if not df_base.empty and currency != account.currency:  # in the account's currency too, if it differs
        series.append((df_base.iloc[:, 0].dropna(), account.currency))
    for values, curr in series:
        values = in_window(values, shown, prices.index[-1])
        if values.empty:
            continue
        labels = [f'{day:%Y/%m/%d}' for day in values.index]
        if curr in live and live[curr][1].date() > values.index[-1].date():  # today's live price, after the closes
            price, at = live[curr]
            values = pd.concat([values, pd.Series([price], index=[pd.Timestamp(at)])])
            labels.append(f'{at:%Y/%m/%d %H:%M} (live)')
        fig.add_trace(
            go.Scatter(
                x=values.index,
                y=values.values,
                text=labels,
                name=with_window_return(f'{df.columns[0]} [{curr}]', returns_from_start(values)),
                mode='lines',
                hovertemplate='%{text}: %{y}<extra></extra>',
            )
        )
    return with_ui_revision(legend_inside(fig), ticker, shown, adjusted), name, options, value
