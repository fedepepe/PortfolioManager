"""Components and figures shared by the pages."""

import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from dash import dcc, html, no_update

from portfolio_manager.analytics.metrics import CUM_TWR_LABEL, Metrics, to_str_risk_metrics
from portfolio_manager.storage.files import PD_DATA_TYPES

# Styling
SIDEBAR_STYLE = {
    'position': 'fixed',
    'top': 0,
    'bottom': 0,
    'width': '10rem',
    'padding': '2rem 0rem',
}
CONTENT_STYLE = {
    'margin-left': '12rem',
    'padding': '2rem 0rem',
}

LAYOUT_TEMPLATE = 'plotly_dark'

# colours of the series in the charts, in their order (those of the dark plotly theme)
SERIES_COLORS = list(pio.templates[LAYOUT_TEMPLATE].layout.colorway)


def loading_wrapper(children) -> dcc.Loading:
    """Show a spinner while the children are loading."""
    return dcc.Loading(type='default', children=children)


def with_picked_option(new_options: list[dict], value, options: list[dict] | None) -> list[dict]:
    """The options of a search dropdown, with the picked one kept among them (otherwise it is no longer displayed)."""
    if value is not None and value not in [o['value'] for o in new_options]:
        new_options += [o for o in (options or []) if o['value'] == value]
    return new_options


def card_wrapper(children) -> dbc.Card:
    """Card with the background color of the figures."""
    return dbc.Card(children=children, body=True, color=pio.templates['plotly_dark'].layout.plot_bgcolor)


def get_fig_empty() -> go.Figure:
    """Empty figure, shown until the real one is drawn: the background of the dark theme without the theme itself
    (7 KB less to send and draw for each chart of a page).
    """
    dark = pio.templates[LAYOUT_TEMPLATE].layout
    return go.Figure(
        layout=go.Layout(
            template={},
            paper_bgcolor=dark.paper_bgcolor,
            plot_bgcolor=dark.plot_bgcolor,
            xaxis={'visible': False},
            yaxis={'visible': False},
        )
    )


def follow_account(built: dict | None, page: str, account_name: str) -> dict:
    """The pages built in the browser (see sidebar.page_key) after the account was changed on the page itself: the
    page shows it already, so it is not built again at its next visit (the other pages are).
    """
    built = dict(built or {})
    if built.get(page):
        built[page] = [account_name, *built[page][1:]]
    return built


def with_ui_revision(fig: go.Figure, *parts) -> go.Figure:
    """Keep the zoom and the legend state across redraws while the parts (account, window, ...) stay the same."""
    return fig.update_layout(uirevision=' '.join(str(part) for part in parts))


# PERFORMANCE METRICS TABLE: one column per entry of risk_metrics_dct (label -> risk metrics, None if missing)
def header_label(label: str) -> list:
    """A column title, its lines split where it has <br>."""
    lines = label.split('<br>')
    parts = []
    for n, line in enumerate(lines):
        parts += [line] if n == 0 else [html.Br(), line]
    return parts


# PERFORMANCE METRICS TABLE: one column per entry of risk_metrics_dct (label -> risk metrics, None if missing)
def metrics_table(risk_metrics_dct: dict[str, PD_DATA_TYPES | None], currency: str | None = None) -> html.Table:
    """Table of performance metrics, one column per entry (None: empty column): a table of the page (assets/
    tables.css), as tall as its rows, its text centred vertically, the rows in alternating dark greys. The title of
    each series is underlined in the colour of its line in the chart next to the table (the series in the same order).
    """
    columns = [
        to_str_risk_metrics(m, currency) if m is not None else pd.Series(name='Parameter', dtype=str)
        for m in risk_metrics_dct.values()
    ]
    perf_df = pd.concat(columns, axis=1)
    perf_df = perf_df.drop([Metrics.BETA_OVERALL.title, Metrics.SKEWNESS.title], errors='ignore')
    values = perf_df.round(3).replace(np.nan, '')
    titles = [
        html.Th(header_label(label), style={'borderBottom': f'3px solid {SERIES_COLORS[n % len(SERIES_COLORS)]}'})
        for n, label in enumerate(risk_metrics_dct)
    ]
    header = html.Tr([html.Th('Performance Metric'), *titles])
    rows = [html.Tr([html.Td(metric)] + [html.Td(value) for value in row]) for metric, row in values.iterrows()]
    return html.Table([html.Thead(header), html.Tbody(rows)], className='metrics-table')


# TIME WINDOWS OF THE TIME-SERIES CHARTS: buttons above the chart; the series cut to the window, returns from 0%
ALL_WINDOW = 'All'
YTD_WINDOW = 'YtD'
TIME_WINDOWS = {
    '1M': pd.DateOffset(months=1),
    '3M': pd.DateOffset(months=3),
    '6M': pd.DateOffset(months=6),
    '1Y': pd.DateOffset(years=1),
    '3Y': pd.DateOffset(years=3),
    '5Y': pd.DateOffset(years=5),
    '10Y': pd.DateOffset(years=10),
    YTD_WINDOW: None,
    ALL_WINDOW: None,
}


def window_id(graph_id: str) -> str:
    """Id of the window buttons of a chart."""
    return f'{graph_id}-window'


def window_buttons(graph_id: str) -> dbc.RadioItems:
    """The time windows of a chart as a row of buttons (assets/windows.css), the selected one highlighted; filled by
    the chart's callback with the windows its history covers (window_choice), remembered while the browser is open.
    """
    return dbc.RadioItems(
        id=window_id(graph_id),
        options=[],
        value=ALL_WINDOW,
        className='btn-group window-buttons',
        inputClassName='btn-check',
        labelClassName='btn btn-outline-secondary btn-sm',
        labelCheckedClassName='active',
        persistence=True,
        persistence_type='session',
    )


WINDOW_HEADER_MARGIN = 40  # pixels: top margin of a chart with time windows, where its buttons and title are


def title_id(graph_id: str) -> str:
    """Id of the title of a chart with time windows (its callbacks may change it)."""
    return f'{graph_id}-title'


def windowed_graph(graph_id: str, figure: go.Figure | None = None, title: str = '', fill: bool = False) -> html.Div:
    """A chart with its time-window buttons and its title at the top left, over the chart's top margin (keep it at
    least WINDOW_HEADER_MARGIN); the spinner over the chart only, the buttons stay visible (assets/windows.css);
    filling, the chart as tall as its container (its height set by the page's styles).
    """
    figure = figure if figure is not None else get_fig_empty()
    graph = dcc.Graph(id=graph_id, figure=figure, responsive=True if fill else 'auto')
    header = html.Div(
        [window_buttons(graph_id), html.Span(title, id=title_id(graph_id), className='window-title')],
        className='window-header',
    )
    return html.Div([header, loading_wrapper(graph)], className='windowed-graph')


def window_start(window: str, end: pd.Timestamp) -> pd.Timestamp | None:
    """The day whose close the window's returns start from: a period before the end, the last day of the previous
    year (YtD) or none (All: the whole history).
    """
    if window == YTD_WINDOW:
        return pd.Timestamp(end.year - 1, 12, 31)
    offset = TIME_WINDOWS.get(window)
    return None if offset is None else end - offset


def available_windows(index: pd.DatetimeIndex) -> list[str]:
    """The windows a history covers entirely (All always, none without history)."""
    if len(index) == 0:
        return []
    first, end = index.min(), index.max()
    return [w for w in TIME_WINDOWS if w == ALL_WINDOW or first <= window_start(w, end)]


def window_choice(window: str | None, index: pd.DatetimeIndex) -> tuple[str, list[dict], str]:
    """For a chart's callback: the window to draw (All if the history does not cover the selected one), the options of
    its buttons and the new value of the buttons (no_update if unchanged, so that the browser keeps remembering the
    choice).
    """
    windows = available_windows(index)
    shown = window if window in windows else ALL_WINDOW
    return shown, [{'label': w, 'value': w} for w in windows], (shown if shown != window else no_update)


def in_window(data: pd.Series | pd.DataFrame, window: str, end: pd.Timestamp) -> pd.Series | pd.DataFrame:
    """The rows of the window up to end, from the last day on or before its start (the base of its returns); all of
    them if the data starts later.
    """
    data = data.loc[:end]
    start = window_start(window, end)
    if start is None:
        return data
    before = data.index[data.index <= start]
    return data.loc[before[-1] :] if len(before) else data


def returns_from_start(levels: pd.Series) -> pd.Series:
    """Cumulative returns from the first value (0%): levels are values growing with the returns (NAV, prices,
    1 + cumulative return).
    """
    return levels / levels.iloc[0] - 1.0 if len(levels) else levels


def window_returns(levels: pd.Series, window: str, end: pd.Timestamp) -> pd.Series:
    """Cumulative returns over the window, 0% on its base day (levels: see returns_from_start)."""
    return returns_from_start(in_window(levels.dropna(), window, end))


def with_window_return(label: str, returns: pd.Series) -> str:
    """A legend entry with the return over the window, e.g. Portfolio +6.4%."""
    returns = returns.dropna()
    return f'{label} {returns.iloc[-1]:+.1%}' if len(returns) else label


# legend of the cumulative returns, across under the plot (under the dates and their title): the bottom margin
# leaves room for both
RETURNS_LEGEND = dict(orientation='h', x=0.5, xanchor='center', yref='container', y=0.01, yanchor='bottom')
RETURNS_BOTTOM_MARGIN = 110

# legend inside a line chart (legend_inside): its size estimated as fractions of the plot (its pixels are not known
# on the server), enough to pick the emptiest corner
LEGEND_WIDTH = 0.3
LEGEND_ENTRY_HEIGHT = 0.07
LEGEND_MARGIN = 0.01  # between the legend and the edges of the plot
LEGEND_CORNERS = [('left', 'top'), ('right', 'top'), ('left', 'bottom'), ('right', 'bottom')]  # preferred first


def legend_corner(fig: go.Figure) -> tuple[str, str]:
    """The corner of the plot where a vertical legend of its traces covers the fewest of their points (the first
    of LEGEND_CORNERS on a tie), the points placed by their position within the ranges of all the traces.
    """
    points = []
    for trace in fig.data:
        x = pd.to_datetime(pd.Series(trace.x), errors='coerce')
        y = pd.to_numeric(pd.Series(trace.y), errors='coerce')
        points.append(pd.DataFrame({'x': x.astype('int64', errors='ignore'), 'y': y}).dropna())
    xy = pd.concat(points) if points else pd.DataFrame(columns=['x', 'y'])
    if xy.empty:
        return LEGEND_CORNERS[0]
    xy = xy.astype(float)
    span = (xy.max() - xy.min()).replace(0.0, 1.0)
    xy = (xy - xy.min()) / span  # 0..1 across the plot
    width, height = LEGEND_WIDTH, LEGEND_ENTRY_HEIGHT * len(fig.data) + 2 * LEGEND_MARGIN

    def covered(corner: tuple[str, str]) -> int:
        in_x = xy['x'] <= width if corner[0] == 'left' else xy['x'] >= 1 - width
        in_y = xy['y'] >= 1 - height if corner[1] == 'top' else xy['y'] <= height
        return int((in_x & in_y).sum())

    return min(LEGEND_CORNERS, key=covered)  # min keeps the first of the corners covering the fewest


def legend_inside(fig: go.Figure) -> go.Figure:
    """The legend of a line chart, one entry per line, inside the plot in its emptiest corner (legend_corner): clear
    of the window buttons, the title and the toolbar above the plot; on a translucent background.
    """
    side, edge = legend_corner(fig)
    return fig.update_layout(
        legend=dict(
            orientation='v',
            x=LEGEND_MARGIN if side == 'left' else 1 - LEGEND_MARGIN,
            xanchor=side,
            y=1 - LEGEND_MARGIN if edge == 'top' else LEGEND_MARGIN,
            yanchor=edge,
            bgcolor='rgba(17, 17, 17, 0.7)',  # the dark theme's background, translucent
            bordercolor='rgba(242, 245, 250, 0.3)',
            borderwidth=1,
        )
    )


def get_fig_cum_returns(levels: dict[str, pd.Series], window: str = ALL_WINDOW) -> go.Figure:
    """Cumulative returns of the series (label -> levels, see returns_from_start) over the time window, each from 0% on
    its first day, the legend (under the plot, across) with the return over the window; the window ends on the last
    day of the first series.
    """
    fig = go.Figure(
        layout=go.Layout(
            template=LAYOUT_TEMPLATE,
            yaxis=dict(title=dict(text=CUM_TWR_LABEL), tickformat='.0%'),
            legend=RETURNS_LEGEND,
            margin=dict(t=WINDOW_HEADER_MARGIN, b=RETURNS_BOTTOM_MARGIN),
        )
    )
    end = next(iter(levels.values())).dropna().index[-1]
    for label, series in levels.items():
        returns = window_returns(series, window, end)
        fig.add_trace(
            go.Scatter(
                x=returns.index,
                y=returns.values,
                name=with_window_return(label, returns),
                mode='lines',
                hovertemplate='%{x|%Y/%m/%d}: %{y:.2%}<extra></extra>',
            )
        )
    return fig


def compute_corr_mat(df) -> pd.DataFrame:
    """Correlation matrix of the columns of df, lower triangle only, rows in reverse order."""
    corr_mat = df.corr()
    corr_mat = np.tril(corr_mat)
    corr_mat[np.triu_indices(corr_mat.shape[0], 1)] = np.nan
    corr_df = pd.DataFrame(corr_mat, columns=df.columns, index=df.columns)
    return corr_df.loc[list(reversed(df.columns)), :]
