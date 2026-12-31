"""Dash application: layout shared by all pages and the stores of the browser."""

import dash_bootstrap_components as dbc
from dash import Dash, dcc, html

from portfolio_manager.dashboard.common import CONTENT_STYLE
from portfolio_manager.dashboard.sidebar import page_containers, sidebar

app = Dash(
    __name__,
    requests_pathname_prefix='/portfolio_manager/',
    external_stylesheets=[dbc.themes.SLATE, dbc.icons.FONT_AWESOME],  # theme, icons
    meta_tags=[{'name': 'portfolio', 'content': 'width=device-width'}],
)

# Content: a container per page (see sidebar.switch_content)
content = html.Div(page_containers(), id='page-content', style=CONTENT_STYLE)

# App Layout
app.layout = dbc.Container(
    html.Div(
        [
            # selected account, kept per browser
            dcc.Store(id='store-account', storage_type='local'),
            # changed by an update of the data, triggers a redraw of the figures
            dcc.Store(id='store-data-version'),
            # the pages built in the browser, and what each was built from (see sidebar.page_key)
            dcc.Store(id='store-pages'),
            sidebar,
            content,
        ]
    ),
    fluid=True,
    className='dashboard-container',
)
