"""Markets page: monthly returns of sectors, world indices, bonds, commodities, currencies and crypto."""

import math
import re

import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, callback, dcc, html
from plotly.subplots import make_subplots

from portfolio_manager.analytics.markets import market_returns, refresh_market_data
from portfolio_manager.analytics.price_updates import user_download
from portfolio_manager.config.markets import MarketInstrument
from portfolio_manager.dashboard.common import LAYOUT_TEMPLATE, loading_wrapper
from portfolio_manager.storage.queries import query_market_instruments

# red for losses, white at 0%, green for gains
COLOR_SCALE = [[0.0, 'rgb(215, 25, 28)'], [0.5, 'rgb(255, 255, 255)'], [1.0, 'rgb(26, 150, 65)']]
# the cells as small as their text allows (pixels): a month's return (e.g. +12.3%), the total, and a row
CELL_WIDTH = 58
TOTAL_WIDTH = 100  # its title too: Last 12 months
ROW_HEIGHT = 22
# each table's color scale at its right (pixels): a small gap, then the scale with its labels (e.g. +60%), and a wider
# gap between the months' scale and the totals
SCALE_GAP = 14
SCALE_WIDTH = 60
TABLES_GAP = SCALE_GAP + SCALE_WIDTH + 30
LABEL_CHAR_WIDTH = 7  # the instruments' names at the left (12-pixel font): their space from the longest one
TOP_MARGIN = 60  # the months' titles
TOTAL_COLUMN = 'Last 12 months'


def scale_limit(values: np.ndarray) -> float:
    """Largest absolute value (the end of a scale symmetric around 0); a tiny value if there is none."""
    finite = np.abs(values[np.isfinite(values)])
    return float(finite.max()) if finite.size and finite.max() > 0 else 1e-9


def percent(value: float) -> str:
    """A return as text, e.g. +2.3% (empty if unknown)."""
    return '' if value is None or not math.isfinite(value) else f'{value:+.1%}'


def get_fig_market_returns(returns: pd.DataFrame, totals: pd.Series, instruments: list[MarketInstrument]) -> go.Figure:
    """Two tables side by side, scrolling together: the monthly returns (ticker x month) and their total, each with its
    own color scale (red, white at 0%, green), symmetric around 0 up to its largest absolute return; the instruments
    in groups, each under a title row.
    """
    labels, monthly, total = [], [], []
    columns = [
        c for c in returns.columns if returns[c].notna().any()
    ]  # a month not started yet (e.g. on 1 Jan) left out
    for group in dict.fromkeys(i.group for i in instruments):
        labels.append(f'<b>{group}</b>')  # a title row, without values
        monthly.append([np.nan] * len(columns))
        total.append([np.nan])
        for instrument in (i for i in instruments if i.group == group):
            labels.append(f'{instrument.label} ({instrument.ticker})')
            row = returns.loc[instrument.ticker] if instrument.ticker in returns.index else pd.Series(dtype=float)
            monthly.append([row.get(c, np.nan) for c in columns])
            total.append([totals.get(instrument.ticker, np.nan)])
    monthly, total = np.array(monthly, dtype=float), np.array(total, dtype=float)
    month_labels = [p.strftime('%b %y') for p in columns]

    months_width = CELL_WIDTH * len(columns)
    plot_width = months_width + TABLES_GAP + TOTAL_WIDTH
    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        column_widths=[months_width, TOTAL_WIDTH],
        horizontal_spacing=TABLES_GAP / plot_width,
    )
    # the left edge of each scale, SCALE_GAP after its table (in fractions of the tables' width)
    scales = [(months_width + SCALE_GAP) / plot_width, (plot_width + SCALE_GAP) / plot_width]
    for col, values, x, scale_x in [(1, monthly, month_labels, scales[0]), (2, total, [TOTAL_COLUMN], scales[1])]:
        limit = scale_limit(values)
        fig.add_trace(
            go.Heatmap(
                z=values,
                x=x,
                y=labels,
                text=[[percent(v) for v in row] for row in values],
                texttemplate='%{text}',
                textfont={'color': 'black', 'size': 11},
                hovertemplate='%{y}<br>%{x}: %{text}<extra></extra>',
                colorscale=COLOR_SCALE,
                zmin=-limit,
                zmax=limit,
                zmid=0.0,
                xgap=1,
                ygap=1,
                colorbar={
                    'x': scale_x,
                    'xanchor': 'left',
                    'xpad': 0,
                    'tickformat': '+.0%',
                    'thickness': 12,
                    'len': 0.6,
                },
            ),
            row=1,
            col=col,
        )
    fig.update_yaxes(autorange='reversed', showgrid=False, ticklabelstandoff=10)  # space before the table
    fig.update_xaxes(side='top', showgrid=False)
    # a fixed size: the cells keep their width whatever the width of the page (the names at the left grow their margin
    # if longer than estimated)
    left = LABEL_CHAR_WIDTH * max((len(re.sub('<[^>]+>', '', label)) for label in labels), default=0) + 20
    fig.update_layout(
        template=LAYOUT_TEMPLATE,
        autosize=False,
        width=left + plot_width + SCALE_GAP + SCALE_WIDTH,
        height=ROW_HEIGHT * len(labels) + TOP_MARGIN + 10,
        margin={'l': left, 'r': SCALE_GAP + SCALE_WIDTH, 't': TOP_MARGIN, 'b': 10},
    )
    return fig


def market_tables() -> tuple[go.Figure, str]:
    """The tables of the stored market data, and when it ends (the stored closes read once for both)."""
    returns, totals, last_day = market_returns()
    text = f'Last close: {last_day:%d %b %Y}' if last_day is not None else 'No market data yet: press Update'
    return get_fig_market_returns(returns, totals, query_market_instruments()), text


# DASHBOARD
def build_content_markets() -> html.Div:
    """Layout of the Markets page (the stored data; Update downloads the new days)."""
    figure, last_close = market_tables()
    return html.Div(
        dbc.Card(
            dbc.CardBody(
                [
                    dbc.Row(
                        [
                            dbc.Col(
                                [
                                    html.H4('Market returns'),
                                    html.Div(
                                        'Last 12 monthly returns, up to date for the current month, and their total; '
                                        'each instrument in its own currency, total returns.',
                                        className='text-muted',
                                    ),
                                ],
                                width=9,
                            ),
                            dbc.Col(
                                [
                                    dbc.Button('Update market data', id='button-update-markets', color='primary'),
                                    html.Div(last_close, id='text-markets-status', className='text-muted mt-1'),
                                ],
                                width=3,
                                className='text-end',
                            ),
                        ],
                        className='mb-3',
                    ),
                    loading_wrapper(dcc.Graph(id='fig-market-returns', figure=figure)),
                ]
            ),
            color='dark',
        )
    )


@callback(
    Output('fig-market-returns', 'figure'),
    Output('text-markets-status', 'children'),
    Input('button-update-markets', 'n_clicks'),
    prevent_initial_call=True,
    running=[(Output('button-update-markets', 'disabled'), True, False)],  # no second click while it downloads
)
def update_markets(n_clicks) -> tuple[go.Figure, str]:
    """Download the new days of the market data (the button disabled until it ends), then redraw the tables."""
    with user_download():
        results = refresh_market_data()
    failed = f' ({results["failed"]} failed)' if results.get('failed') else ''
    figure, last_close = market_tables()
    return figure, last_close + failed
