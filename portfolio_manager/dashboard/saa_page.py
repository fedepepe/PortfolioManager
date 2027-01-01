"""Strategic Asset Allocation page: an allocation of the account built in four steps (asset class weights, sub-classes
of the classes, instruments of each part with manual or optimized weights, backtest), its summary, and the named
allocations saved for the account.

The allocation being edited is kept in the browser (store saa-allocation, plain data); the steps' controls are drawn
from it when a step is shown or an allocation is loaded, and each change of a control updates it. A step whose content
is complete gets a check mark on its tab.
"""

import logging
import time
from datetime import datetime

import dash_ag_grid as dag
import dash_bootstrap_components as dbc
import pandas as pd
import plotly.graph_objects as go
from dash import ALL, MATCH, Input, Output, State, callback, clientside_callback, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate

from portfolio_manager.analytics.metrics import Metrics
from portfolio_manager.analytics.price_updates import UPDATER, status_text, user_download
from portfolio_manager.analytics.saa import split_values
from portfolio_manager.backtest.saa import BENCHMARK_LABEL, PORTFOLIO_LABEL, backtest_allocation
from portfolio_manager.backtest.workflows import account_benchmark, refresh_benchmark
from portfolio_manager.config.accounts import Account, get_account, list_accounts
from portfolio_manager.config.allocations import (
    ASSET_CLASSES,
    BENCHMARK_NAME,
    DEFAULT_INITIAL_CAPITAL,
    PRESETS,
    REBALANCING_FREQ_LABELS,
    Allocation,
    percent_text,
)
from portfolio_manager.dashboard.common import (
    ALL_WINDOW,
    LAYOUT_TEMPLATE,
    WINDOW_HEADER_MARGIN,
    card_wrapper,
    follow_account,
    get_fig_cum_returns,
    get_fig_empty,
    in_window,
    loading_wrapper,
    metrics_table,
    window_choice,
    window_id,
    windowed_graph,
    with_ui_revision,
)
from portfolio_manager.dashboard.saa_data import (
    ALLOCATION_LABEL,
    SPLIT_OPTIONS,
    SavedBacktest,
    allocation_from_benchmark,
    benchmark_from_allocation,
    bucket_key,
    can_be_benchmark,
    candidate_rows,
    completed_steps,
    delete_saved_backtest,
    fraction,
    has_saved_backtest,
    new_allocation,
    parse_bucket_key,
    saved_backtest,
    set_bucket_selection,
    set_bucket_weights,
    set_class_targets,
    set_instrument_weights,
    set_split,
    start_text,
    summary_rows,
    warm_up,
    weights_total_class,
)
from portfolio_manager.market_data.freshness import due_listings, latest_final_day, update_listings
from portfolio_manager.optimization.settings import ALLOCATION_STRATS_LABELS, OPTIMIZATION_FREQ_LABELS, AllocationStrats
from portfolio_manager.storage.queries import (
    delete_allocation,
    list_allocations,
    query_allocation,
    save_allocation,
    save_benchmark,
)

logger = logging.getLogger(__name__)

NEW = '__new__'  # the "new allocation" entry of the allocations dropdown
BENCHMARK = (
    '__benchmark__'  # its entry loading the account's benchmark as a new allocation (see allocation_from_benchmark)
)
NOT_SAVED = (None, NEW, BENCHMARK)  # the entries without a saved allocation
STEPS = {
    'classes': '1 · Asset classes',
    'splits': '2 · Sub-classes',
    'instruments': '3 · Instruments',
    'backtest': '4 · Backtest',
}
DONE_CLASS = 'saa-done'  # tab label of a complete step: a green check mark after it (assets/saa.css)
NO_SPLIT = 'none'
DROPDOWN_WIDTH = {'S': '8rem', 'M': '11rem', 'L': '14rem'}  # dropdowns as wide as their longest option
PCT_INPUT_WIDTH = '7.5rem'
CLEARABLE_INPUT_WIDTH = '9.5rem'  # a percent input with its button emptying it
CLEARABLE_INPUTS = [
    'saa-tolerance',
    'saa-sub-tolerance',
    'saa-max-weight',
    'saa-max-vol',
    'saa-target-vol',
]  # a percentage box: room for 100.5 or its placeholder (e.g. no limit) and the % sign
PCT_INPUT_HEIGHT = '31px'  # a small box (form-control-sm)
OVERRIDDEN = '(overridden by optimization)'  # next to the weights of steps 1 and 2 with optimized weights
CLASS_INPUTS = [{'type': 'saa-class', 'index': c} for c in ASSET_CLASSES]
SETTINGS_INPUTS = [
    'saa-mode',
    'saa-rebalancing',
    'saa-method',
    'saa-opt-freq',
    'saa-tolerance',
    'saa-sub-tolerance',
    'saa-max-weight',
    'saa-max-vol',
    'saa-target-vol',
    'saa-txn-prop',
    'saa-txn-fixed',
    'saa-txn-max',
    'saa-initial-capital',
]
# a candidates' grid before the browser narrows it to its columns (fit_grid_width)
GRID_STYLE = {'height': '300px', 'width': '1100px', 'maxWidth': '100%'}
# a grid being updated stays visible, dimmed
LOADING_OVERLAY = {'visibility': 'visible', 'opacity': 0.4}
PCT = "params.value == null ? '' : d3.format('.1%')(params.value)"
CANDIDATE_COLUMNS = [
    {'field': 'ticker', 'headerName': 'Ticker'},
    {'field': 'name', 'headerName': 'Name', 'maxWidth': 300, 'tooltipField': 'name'},
    {'field': 'currency', 'headerName': 'Curr.'},
    {
        'field': 'traded_value',
        'headerName': 'Traded/day',
        'valueFormatter': {'function': "params.value == null ? '' : d3.format('.3s')(params.value)"},
    },
    {
        'headerName': 'Hedged',
        'valueGetter': {'function': "params.data.hedged ? (params.data.hedge_currency || 'yes') : ''"},
    },
    {'field': Metrics.LAST_YEAR_RETURN.name, 'headerName': '1Y', 'valueFormatter': {'function': PCT}},
    {'field': Metrics.ANN_3Y_RETURN.name, 'headerName': '3Y p.a.', 'valueFormatter': {'function': PCT}},
    {'field': Metrics.VOLATILITY.name, 'headerName': 'Vol.', 'valueFormatter': {'function': PCT}},
    {
        'field': Metrics.SHARPE_RATIO.name,
        'headerName': 'Sharpe',
        'valueFormatter': {'function': "params.value == null ? '' : d3.format('.2f')(params.value)"},
    },
    {'field': Metrics.MAX_DD.name, 'headerName': 'Max DD', 'valueFormatter': {'function': PCT}},
]


def labelled(label: str, control, width: int | str) -> dbc.Col:
    """Column with a control and its label (on one line)."""
    return dbc.Col([dbc.Label(label, className='small mb-1 text-nowrap'), control], width=width)


def grid_cell(label: str, control) -> html.Div:
    """A control and its label (on one line), in a cell of a grid."""
    return html.Div([dbc.Label(label, className='small mb-1 text-nowrap d-block'), control])


def sized(dropdown: dcc.Dropdown, size: str) -> html.Div:
    """A dropdown of a fixed width (DROPDOWN_WIDTH), not stretched to its column."""
    return html.Div(dropdown, style={'width': DROPDOWN_WIDTH[size]})


def pct_input(
    control_id,
    value=None,
    disabled: bool = False,
    placeholder: str = '',
    live: bool = False,
    step: float = 0.5,
    clearable: bool = False,
    width: str | None = None,
) -> dbc.InputGroup:
    """Numeric input in percent; a live one reports every keystroke (for totals updated while typing), the others when
    the value is complete (Enter or leaving the field). A clearable one has a small button emptying it (its
    placeholder then shows: none, no limit), with the id {control_id}-clear.
    """
    clear = []
    if clearable:
        clear = [
            dbc.Button(
                html.I(className='fa-solid fa-xmark'),
                id=f'{control_id}-clear',
                color='secondary',
                outline=True,
                size='sm',
                title=f'Set to {placeholder}',
                n_clicks=0,
            )
        ]
    return dbc.InputGroup(
        [
            dbc.Input(
                id=control_id,
                type='number',
                min=0,
                max=100,
                step=step,
                value=value,
                disabled=disabled,
                placeholder=placeholder,
                size='sm',
                debounce=not live,
            ),
            dbc.InputGroupText('%'),
            *clear,
        ],
        size='sm',
        style={'width': width or (CLEARABLE_INPUT_WIDTH if clearable else PCT_INPUT_WIDTH)},
    )


def capital_text(amount: float) -> str:
    """An amount of the initial capital for its box, with points between the thousands: 1.000.000."""
    return f'{amount:,.0f}'.replace(',', '.')


def parse_capital(text) -> float | None:
    """The initial capital typed in its box (points, commas, apostrophes and spaces between the thousands allowed;
    empty: the default); None if it is not a whole positive number.
    """
    if text in (None, ''):
        return DEFAULT_INITIAL_CAPITAL
    digits = str(text).strip()
    for separator in ('.', ',', "'", ' '):
        digits = digits.replace(separator, '')
    return float(digits) if digits.isdigit() and int(digits) > 0 else None


def pct(fraction_value: float | None) -> float | None:
    """A fraction as a rounded percentage for a control."""
    return None if fraction_value is None else round(100 * fraction_value, 2)


def total_text(total: float, text: str) -> html.Span:
    """A total of weights, green at 100%, red above, yellow below."""
    return html.Span(text, className=weights_total_class(total))


def overridden_note(index: str, optimized: bool = False) -> html.Span:
    """The note next to a weight of steps 1 and 2 that the optimization overrides (empty with manual weights)."""
    return html.Span(
        OVERRIDDEN if optimized else '', id={'type': 'saa-overridden', 'index': index}, className='small text-muted'
    )


# LAYOUT
def classes_section() -> html.Div:
    """Step 1: a preset and the weight of each asset class."""
    rows = [
        dbc.Row(
            [
                dbc.Col(dbc.Label(c, className='mb-0'), style={'flex': '0 0 9rem'}),
                dbc.Col(pct_input(CLASS_INPUTS[n], live=True), width='auto'),
                dbc.Col(overridden_note(c), width='auto'),
            ],
            className='mb-1',
            align='center',
        )
        for n, c in enumerate(ASSET_CLASSES)
    ]
    return html.Div(
        [
            dbc.Row(
                labelled(
                    'Start from a preset',
                    sized(
                        dcc.Dropdown(list(PRESETS), id='saa-preset', placeholder='Choose a preset', clearable=False),
                        'L',
                    ),
                    width='auto',
                ),
                className='mb-3',
            ),
            *rows,
            html.Div(id='saa-class-total', className='mt-2'),
        ]
    )


def instruments_section() -> html.Div:
    """Step 3: the candidate filters and one card per bucket (drawn on demand)."""
    return html.Div(
        [
            dbc.Row(
                [
                    dbc.Col(
                        dbc.Checklist(
                            options=[
                                {'label': 'Show only products traded in portfolio currency', 'value': 'currency'},
                                {'label': 'Show leveraged and inverse products', 'value': 'leveraged'},
                            ],
                            value=['currency'],
                            id='saa-filters',
                            switch=True,
                        ),
                        width='auto',
                    ),
                ],
                className='mb-3',
            ),
            # the background update of the prices (analytics.price_updates)
            html.Div(id='saa-price-status', className='small text-muted mb-2'),
            # the spinner only while all the cards are drawn: a grid being updated stays visible
            dcc.Loading(html.Div(id='saa-buckets'), target_components={'saa-buckets': 'children'}),
        ]
    )


def weights_settings(run: list) -> html.Div:
    """Step 4, before the backtest: a card with the weight mode and the transaction costs on the first line, the run
    controls on its right (not moving when the mode changes), and the settings of the mode under them (rebalancing of
    manual weights; method and frequency of optimized ones), column by column; the constraints of optimized weights
    in their own card below.
    """
    method_options = [{'label': v, 'value': k.value} for k, v in ALLOCATION_STRATS_LABELS.items()]
    constraints = dbc.Card(
        dbc.CardBody(
            [
                html.H6('Constraints', className='mb-2'),
                # one grid: the tolerances on the first line, the other limits under them, column by column
                html.Div(
                    [
                        grid_cell(
                            'Asset class tolerance (±)', pct_input('saa-tolerance', placeholder='none', clearable=True)
                        ),
                        grid_cell(
                            'Sub-class tolerance (±)',
                            pct_input('saa-sub-tolerance', placeholder='none', clearable=True),
                        ),
                        html.Div(),
                        grid_cell(
                            'Max weight per instrument',
                            pct_input('saa-max-weight', placeholder='no limit', clearable=True),
                        ),
                        grid_cell(
                            'Max volatility (Max Sharpe)',
                            pct_input('saa-max-vol', placeholder='no limit', clearable=True),
                        ),
                        grid_cell(
                            'Target volatility (Max return)',
                            pct_input('saa-target-vol', placeholder='none', clearable=True),
                        ),
                    ],
                    style={
                        'display': 'grid',
                        'gridTemplateColumns': 'repeat(3, max-content)',
                        'columnGap': '1.5rem',
                        'rowGap': '0.5rem',
                    },
                ),
                html.Div(
                    'The weights of the asset classes and sub-classes are the targets: each may move within its '
                    'tolerance (in points of the portfolio); without a tolerance, the optimization sets them freely.',
                    className='small text-muted mt-2',
                ),
            ]
        ),
        color='black',
        id='saa-constraints',  # optimized weights only
        className='mb-3',
    )
    mode = dbc.RadioItems(
        options=[{'label': 'Manual', 'value': 'manual'}, {'label': 'Optimized', 'value': 'optimize'}],
        id='saa-mode',
        inline=True,
    )
    fixed_cost = dbc.InputGroup(
        [
            dbc.Input(id='saa-txn-fixed', type='number', min=0, step=1, placeholder='0', size='sm', debounce=True),
            dbc.InputGroupText(id='saa-txn-currency'),
        ],
        size='sm',
        style={'width': '100%'},
    )
    fee_cap = dbc.InputGroup(
        [
            dbc.Input(id='saa-txn-max', type='number', min=0, step=1, placeholder='none', size='sm', debounce=True),
            dbc.InputGroupText(id='saa-cap-currency'),
        ],
        size='sm',
        style={'width': '100%'},
    )
    capital = dbc.InputGroup(
        [
            # text, to show the thousands separators (points): formatted when complete (Enter or leaving the field)
            dbc.Input(id='saa-initial-capital', type='text', inputMode='numeric', size='sm', debounce=True),
            dbc.InputGroupText(id='saa-capital-currency'),
        ],
        size='sm',
        style={'width': '100%'},
    )
    rebalancing = dcc.Dropdown(
        [{'label': v, 'value': k} for k, v in REBALANCING_FREQ_LABELS.items()], id='saa-rebalancing', clearable=False
    )
    frequency = dcc.Dropdown(
        [{'label': v, 'value': k} for k, v in OPTIMIZATION_FREQ_LABELS.items()], id='saa-opt-freq', clearable=False
    )
    settings = dbc.Card(
        dbc.CardBody(
            [
                html.Div(
                    [
                        grid_cell('Weights', mode),
                        grid_cell('Initial capital', capital),
                        grid_cell(
                            'Proportional costs', pct_input('saa-txn-prop', placeholder='0', step=0.01, width='100%')
                        ),
                        grid_cell('Fixed cost per trade', fixed_cost),
                        grid_cell('Fee cap per trade', fee_cap),
                        # the settings of the mode, under the first columns
                        html.Div(grid_cell('Rebalancing', sized(rebalancing, 'S')), id='saa-manual-settings'),
                        html.Div(
                            [
                                grid_cell(
                                    'Method', sized(dcc.Dropdown(method_options, id='saa-method', clearable=False), 'M')
                                ),
                                grid_cell('Optimized every', sized(frequency, 'S')),
                            ],
                            id='saa-optimize-settings',
                            style={'display': 'contents'},  # its two cells in the grid
                        ),
                    ],
                    style={
                        'display': 'grid',
                        # fixed widths: the columns do not move when the mode changes its settings
                        # the boxes of the capital and of the costs of one width, equally spaced
                        'gridTemplateColumns': '13rem repeat(4, 8.5rem)',
                        'columnGap': '1.25rem',
                        'rowGap': '0.75rem',
                        'alignItems': 'end',
                    },
                ),
                # on the right, level with the first row (the labels' height above it): the status of the run, then
                # the button
                html.Div(
                    run,
                    className='d-flex align-items-center justify-content-end gap-2 ms-auto ps-3',
                    style={'marginTop': '1.2rem', 'minWidth': 0},
                ),
            ],
            className='d-flex align-items-start',
        ),
        color='black',
        className='mb-3',
    )
    return html.Div([settings, constraints])


def backtest_section() -> html.Div:
    """Step 4: the weight mode and its settings, then run the backtest; the saved one against the benchmark and the
    portfolio.
    """
    return html.Div(
        [
            # the run button on the right of the weight mode, its status just before it
            weights_settings(
                [
                    # the spinner of a run in its own area, left of the button (not over it)
                    dcc.Loading(
                        html.Div(id='saa-run-status', className='text-end small'),
                        type='circle',
                        parent_style={
                            'minWidth': '2.5rem',
                            'minHeight': '38px',
                            'display': 'flex',
                            'alignItems': 'center',
                            'justifyContent': 'flex-end',
                        },
                    ),
                    dbc.Button(
                        ['Run backtest', html.I(className='fa-solid fa-gears ms-2')],
                        id='saa-run',
                        n_clicks=0,
                        className='text-nowrap flex-shrink-0',
                    ),
                ]
            ),
            html.Div(id='saa-backtest-info', className='mb-2'),
            card_wrapper(windowed_graph('saa-fig-navs')),
            html.Br(),
            # the metrics and the weights one above the other, side by side on wide screens (assets/saa.css)
            html.Div(
                [
                    card_wrapper(html.Div(id='saa-metrics')),
                    card_wrapper(windowed_graph('saa-fig-weights', title='Historical weights')),
                ],
                className='saa-backtest-grid',
            ),
        ]
    )


def build_content_saa(account: Account) -> html.Div:
    """Layout only: the allocation of the account is loaded by the callbacks when the page is shown."""
    header = dbc.Row(
        [
            dbc.Col(
                dcc.Dropdown([a.name for a in list_accounts()], account.name, id='saa-account', clearable=False),
                width=2,
            ),
            dbc.Col(sized(dcc.Dropdown(id='saa-select', clearable=False), 'L'), width='auto'),
            dbc.Col(dbc.Input(id='saa-name', placeholder='Name of the allocation', debounce=True), width=2),
            # the main action stands out; the destructive one is marked red but less prominent
            dbc.Col(dbc.Button('Save', id='saa-save', n_clicks=0, color='success'), width='auto'),
            dbc.Col(dbc.Button('Delete', id='saa-delete', n_clicks=0, color='danger', outline=True), width='auto'),
            # the allocation as the benchmark of the account: manual weights, all of them set
            dbc.Col(
                dbc.Button(
                    'Set as benchmark', id='saa-benchmark', n_clicks=0, color='info', outline=True, disabled=True
                ),
                width='auto',
            ),
            dbc.Col(loading_wrapper(html.Div(id='saa-status'))),
        ],
        align='center',
        className='mb-3',
    )
    sections = {
        'classes': classes_section(),
        'splits': dcc.Loading(html.Div(id='saa-splits'), target_components={'saa-splits': 'children'}),
        'instruments': instruments_section(),
        'backtest': backtest_section(),
    }
    steps = html.Div(
        [
            dbc.Tabs(
                [dbc.Tab(label=v, tab_id=k, id=f'saa-tab-{k}') for k, v in STEPS.items()],
                id='saa-tabs',
                active_tab='classes',
            ),
            *[html.Div(s, id=f'saa-section-{k}', className='pt-3') for k, s in sections.items()],
        ]
    )
    # stays in view while the page scrolls (scrolls itself when taller than the window)
    summary = dbc.Card(
        dbc.CardBody([html.H6('Summary', className='mb-2'), html.Div(id='saa-summary')]),
        color='black',
        style={'position': 'sticky', 'top': '1rem', 'maxHeight': 'calc(100vh - 2rem)', 'overflowY': 'auto'},
    )
    return html.Div(
        dbc.Card(
            [
                dcc.Store(id='saa-allocation'),
                dcc.Store(id='saa-loaded'),  # changed when an allocation is loaded: redraws the steps
                dcc.Store(id='saa-backtest-version'),  # changed by a backtest: redraws its figures
                dcc.Store(id='saa-backtested'),  # the allocation as it was backtested (None: no backtest)
                dcc.Store(id='saa-buckets-drawn'),  # what the cards of step 3 were drawn for (see buckets_drawn)
                dcc.Store(id='saa-splits-drawn'),  # what step 2 was drawn for (see splits_drawn)
                dcc.ConfirmDialog(id='saa-delete-confirm'),  # asked before an allocation is deleted
                dcc.ConfirmDialog(id='saa-benchmark-confirm'),  # asked before the benchmark is replaced
                dcc.ConfirmDialog(id='saa-update-confirm'),  # asked before a backtest when new prices are available
                dcc.Store(id='saa-run-request'),  # a backtest to run without downloading prices first
                dcc.Interval(id='saa-price-status-interval', interval=10_000),  # refreshes the prices status
                html.H4('Strategic Asset Allocation', className='mb-3'),
                header,
                dbc.Row([dbc.Col(steps, width=9), dbc.Col(summary, width=3)]),
            ],
            body=True,
            color='dark',
        ),
        className='saa-page',  # page styles (assets/saa.css)
    )


def splits_content(account: Account, allocation: Allocation) -> list:
    """Step 2: for each class with a weight, whether it is divided into sub-classes and their weights."""
    blocks = []
    for asset_class in allocation.active_classes():
        options = SPLIT_OPTIONS.get(asset_class)
        if options is None:
            blocks.append(html.P(f'{asset_class}: no sub-classes', className='text-muted small'))
            continue
        dropdown = dcc.Dropdown(
            [{'label': 'Not divided', 'value': NO_SPLIT}] + [{'label': v, 'value': k} for k, v in options.items()],
            allocation.splits.get(asset_class, NO_SPLIT),
            id={'type': 'saa-split', 'index': asset_class},
            clearable=False,
        )
        blocks.append(
            dbc.Card(
                dbc.CardBody(
                    [
                        dbc.Row(
                            [
                                dbc.Col(html.H6(asset_class, className='mb-0'), style={'flex': '0 0 15rem'}),
                                dbc.Col(dbc.Label('Divide by', className='mb-0 small'), width='auto'),
                                dbc.Col(sized(dropdown, 'M'), width='auto'),
                            ],
                            align='center',
                        ),
                        html.Div(
                            bucket_inputs(account, allocation, asset_class),
                            id={'type': 'saa-parts', 'index': asset_class},
                        ),
                    ]
                ),
                color='black',
                className='mb-2',
            )
        )
    return blocks or [html.P('Give a weight to at least one asset class first.', className='text-muted')]


def parts_total(allocation: Allocation, asset_class: str) -> html.Span:
    """Total weight of the sub-classes of a class."""
    total = sum(b.weight for b in allocation.buckets if b.asset_class == asset_class)
    return total_text(total, f'Total {percent_text(total)} of {asset_class}')


def bucket_inputs(account: Account, allocation: Allocation, asset_class: str) -> list:
    """The sub-classes of a divided class (home region first, then by number of funds) with their weights in the
    class, and their total (updated while typing).
    """
    split = allocation.splits.get(asset_class)
    if split is None:
        return []
    weights = {b.value: b.weight for b in allocation.buckets if b.asset_class == asset_class}
    funds = split_values(account, asset_class, split)
    rows = [
        dbc.Row(
            [
                dbc.Col(dbc.Label(f'{value} ({n} funds)', className='mb-0 small'), style={'flex': '0 0 15rem'}),
                dbc.Col(
                    pct_input(
                        {'type': 'saa-part', 'index': bucket_key(asset_class, value)},
                        pct(weights.get(value)),
                        live=True,
                    ),
                    width='auto',
                ),
                dbc.Col(
                    overridden_note(
                        bucket_key(asset_class, value),
                        allocation.weight_mode == 'optimize' and bool(weights.get(value)),
                    ),
                    width='auto',
                ),
            ],
            className='mb-1',
            align='center',
        )
        for value, n in funds.items()
    ]
    rows.append(
        html.Div(
            parts_total(allocation, asset_class),
            id={'type': 'saa-parts-total', 'index': asset_class},
            className='small mt-1',
        )
    )
    return [html.Div(rows, className='mt-2')]


def bucket_cards(account: Account, allocation: Allocation, filters: list[str]) -> list:
    """Step 3: one card per bucket with its chosen instruments and its candidates."""
    cards = []
    for asset_class in allocation.active_classes():
        for bucket in allocation.class_buckets(asset_class):
            key = bucket_key(asset_class, bucket.value)
            title = asset_class if bucket.value is None else f'{asset_class} · {bucket.value}'
            rows = candidate_rows(
                account, allocation, asset_class, bucket.value, 'currency' in filters, 'leveraged' in filters
            )
            chosen = [i.ticker for i in allocation.bucket_instruments(asset_class, bucket.value)]
            grid = dag.AgGrid(
                id={'type': 'saa-grid', 'index': key},
                className='ag-theme-alpine-dark',
                columnDefs=CANDIDATE_COLUMNS,
                rowData=rows,
                getRowId='params.data.ticker',
                selectedRows={'ids': chosen},
                dashGridOptions={
                    'rowSelection': {'mode': 'multiRow', 'checkboxes': True, 'headerCheckbox': False},
                    'tooltipShowDelay': 300,
                    # each column as wide as its header and values (the names at most 300 px, the rest in the tooltip)
                    'autoSizeStrategy': {'type': 'fitCellContents'},
                    'defaultColDef': {'suppressHeaderMenuButton': True},
                },
                style=GRID_STYLE,  # narrowed to its columns in the browser (fit_grid_width)
            )
            search = dbc.Input(
                id={'type': 'saa-search', 'index': key},
                placeholder='Search by name, ISIN or ticker',
                debounce=True,
                size='sm',
                style={'width': '16rem'},
            )
            cards.append(
                dbc.Card(
                    dbc.CardBody(
                        # as wide as the table: the search box at its right edge
                        html.Div(
                            [
                                html.Div(
                                    [html.H6(title, className='mb-0 me-3'), search],
                                    className='d-flex justify-content-between align-items-center mb-2',
                                ),
                                html.Div(
                                    chosen_inputs(allocation, asset_class, bucket.value),
                                    id={'type': 'saa-chosen', 'index': key},
                                ),
                                dcc.Loading(grid, overlay_style=LOADING_OVERLAY, delay_show=200),
                            ],
                            style={'width': 'fit-content', 'maxWidth': '100%'},
                        )
                    ),
                    color='black',
                    className='mb-2',
                )
            )
    return cards or [html.P('Give a weight to at least one asset class first.', className='text-muted')]


def chosen_total(allocation: Allocation, asset_class: str, bucket: str | None) -> html.Span:
    """Total manual weight of the chosen instruments of a bucket ('optimized' with optimized weights)."""
    if allocation.weight_mode == 'optimize':
        return html.Span('optimized', className='text-muted')
    total = sum(i.weight for i in allocation.bucket_instruments(asset_class, bucket))
    return total_text(total, f'total {percent_text(total)}')


def chosen_inputs(allocation: Allocation, asset_class: str, bucket: str | None) -> list:
    """The chosen instruments of a bucket with their weights in it (greyed out with optimized weights) and their
    total (updated while typing).
    """
    chosen = allocation.bucket_instruments(asset_class, bucket)
    if not chosen:
        return [html.P('Tick the instruments of this part below.', className='text-muted small mb-2')]
    optimized = allocation.weight_mode == 'optimize'
    items = [
        dbc.Col(
            [
                dbc.Label(i.ticker, className='small mb-1'),
                pct_input({'type': 'saa-weight', 'index': i.ticker}, pct(i.weight), disabled=optimized, live=True),
            ],
            width='auto',
        )
        for i in chosen
    ]
    key = bucket_key(asset_class, bucket)
    items.append(
        dbc.Col(
            html.Div(
                chosen_total(allocation, asset_class, bucket),
                id={'type': 'saa-chosen-total', 'index': key},
                className='small d-flex align-items-center',
                style={'height': PCT_INPUT_HEIGHT},
            ),
            width='auto',
        )
    )
    return [dbc.Row(items, align='end', className='mb-2')]


# FIGURES
def shown_order(labels) -> list[str]:
    """The series of a backtest in the order they are shown: the allocation, the portfolio, the benchmark."""
    order = [ALLOCATION_LABEL, PORTFOLIO_LABEL, BENCHMARK_LABEL]
    return sorted(labels, key=lambda label: order.index(label) if label in order else len(order))


def get_fig_saa_navs(backtest: SavedBacktest, name: str, window: str = ALL_WINDOW) -> go.Figure:
    """The cumulative returns of the allocation (under its name), the benchmark and the portfolio over the time
    window, each from 0% on its first day; the legend with the return over the window.
    """
    levels = {
        name if label == ALLOCATION_LABEL else label: backtest.navs[label]
        for label in shown_order(backtest.navs.columns)
    }
    return get_fig_cum_returns(levels, window)


def saa_monthly_weights(backtest: SavedBacktest, instruments: list[str] | tuple = ()) -> pd.DataFrame:
    """The weights at each month end: the instruments given (those of the allocation, at 0% too, e.g. left out by
    its optimization), the others ever held (above 0.01%) and the cash if ever held.
    """
    weights = backtest.weights.resample('M').last().dropna(how='all')
    return weights.loc[:, (weights.abs() > 1e-4).any() | weights.columns.isin(instruments)]


def get_fig_saa_weights(
    backtest: SavedBacktest, window: str = ALL_WINDOW, instruments: list[str] | tuple = ()
) -> go.Figure:
    """Weight of each instrument and of the cash at each month end over the time window (the instruments given
    shown at 0% too); hovering shows all the weights of a month.
    """
    weights = saa_monthly_weights(backtest, instruments)
    weights = in_window(weights, window, weights.index[-1])  # all the instruments: the same colours in every window
    fig = go.Figure(
        layout=go.Layout(
            template=LAYOUT_TEMPLATE,
            margin=dict(t=WINDOW_HEADER_MARGIN),  # the title above the chart, after its window buttons
            yaxis=dict(tickformat='.0%'),
            # one balloon per month wherever the mouse is (a stacked area only reacts on its edges otherwise)
            hovermode='x unified',
            xaxis=dict(hoverformat='%b %Y'),
            # the instruments in their order, cash last (plotly lists stacked traces in reverse by default)
            legend=dict(orientation='h', yanchor='top', y=-0.1, traceorder='normal'),
        )
    )
    for column in weights.columns:
        fig.add_trace(
            go.Scatter(
                x=weights.index,
                y=weights[column],
                name=str(column),
                stackgroup='weights',
                mode='lines',
                line=dict(width=0.5),
                hovertemplate=f'{column}: %{{y:.1%}}<extra></extra>',
            )
        )
    return fig


def metrics_label(backtest: SavedBacktest, label: str, name: str) -> str:
    """Column title of the metrics table: the allocation under its name, the others with their start when it is
    later than the allocation's.
    """
    if label == ALLOCATION_LABEL:
        return name
    start = backtest.navs[label].first_valid_index()
    return f'{label}<br>from {start:%Y-%m}' if start > backtest.navs.index[0] else label


# CALLBACKS
def _allocation(data: dict | None) -> Allocation:
    return Allocation.from_dict(data) if data else new_allocation()


def _ids(states: list[dict]) -> list[str]:
    return [s['id']['index'] for s in states]


def _options(names: list[str]) -> list[dict]:
    return [{'label': BENCHMARK_NAME, 'value': BENCHMARK}, *({'label': n, 'value': n} for n in names)] + [
        {'label': '+ New allocation', 'value': NEW}
    ]


@callback(
    Output('store-account', 'data', allow_duplicate=True),
    Output('store-pages', 'data', allow_duplicate=True),
    Input('saa-account', 'value'),
    State('store-pages', 'data'),
    prevent_initial_call=True,
)
def select_account_saa(account_name: str, built: dict | None) -> tuple[str, dict]:
    """Remember the account selected on the page (shared with the other pages; the page kept in the browser shows
    it).
    """
    return account_name, follow_account(built, 'saa', account_name)


# load an allocation: the last saved one when the account changes, a new one on request
@callback(
    Output('saa-allocation', 'data'),
    Output('saa-loaded', 'data'),
    Output('saa-backtested', 'data'),
    Output('saa-select', 'options'),
    Output('saa-select', 'value'),
    Output('saa-name', 'value'),
    *[Output(i, 'value') for i in CLASS_INPUTS],
    *[Output(i, 'value') for i in SETTINGS_INPUTS],
    Output('saa-status', 'children', allow_duplicate=True),
    Input('saa-account', 'value'),
    Input('saa-select', 'value'),
    State('saa-allocation', 'data'),
    prevent_initial_call='initial_duplicate',
)
def load_allocation(account_name: str, selected: str | None, current: dict | None) -> tuple:
    """Load the chosen allocation of the account (the last saved one when the account changes, or a new one) and fill
    the controls of the steps with it; its saved backtest counts as the backtest of the allocation as saved. Choosing
    the allocation already shown (e.g. after it was saved) loads nothing. The Benchmark entry loads the account's
    benchmark as a new allocation, not saved; if it cannot, the allocation shown stays and the reason is shown.
    """
    if ctx.triggered_id == 'saa-select' and current is not None and selected == current.get('name'):
        raise PreventUpdate
    names = list_allocations(account_name)
    if ctx.triggered_id != 'saa-select' or selected is None:
        selected = names[0] if names else NEW
    account = get_account(account_name)
    status = None
    if selected == BENCHMARK:
        try:
            allocation = allocation_from_benchmark(account)
        except ValueError as e:
            shown = (current or {}).get('name')
            problem = html.Span(f'Benchmark not loaded: {e}', className='text-danger')
            back = shown if shown in names else NEW
            return (*[no_update] * 4, back, *[no_update] * (1 + len(CLASS_INPUTS) + len(SETTINGS_INPUTS)), problem)
        status = f'Benchmark loaded as "{allocation.name}": change it, backtest it, save it'
    else:
        allocation = query_allocation(account_name, selected) if selected != NEW else None
        if allocation is None:
            allocation, selected = new_allocation(), NEW
    data = allocation.to_dict()
    # a benchmark loaded is not saved: no saved backtest is its backtest
    backtested = data if selected != BENCHMARK and has_saved_backtest(account, allocation.name) else None
    warm_up(account, allocation)  # steps 3 and 4 computed in the background, ready when they are shown
    settings = allocation.settings
    return (
        data,
        time.time(),
        backtested,
        _options(names),
        selected,
        allocation.name,
        *[pct(allocation.class_targets.get(c)) for c in ASSET_CLASSES],
        allocation.weight_mode,
        allocation.rebalancing_freq,
        settings.method.value,
        settings.optimization_freq,
        pct(settings.class_tolerance),
        pct(settings.sub_class_tolerance),
        None if settings.max_asset_exposure >= 1.0 else pct(settings.max_asset_exposure),
        pct(settings.max_vol),
        pct(settings.target_vol),
        pct(allocation.txn_cost_prop),
        allocation.txn_cost_fixed or None,
        allocation.txn_cost_max,
        capital_text(allocation.initial_capital),
        status,
    )


# show the section of the chosen step
@callback(*[Output(f'saa-section-{k}', 'style') for k in STEPS], Input('saa-tabs', 'active_tab'))
def show_step(active_tab: str) -> tuple:
    """Show the section of the active step only."""
    return tuple({} if k == active_tab else {'display': 'none'} for k in STEPS)


# a check mark on the tab of each complete step
@callback(
    *[Output(f'saa-tab-{k}', 'label_class_name') for k in STEPS],
    Input('saa-allocation', 'data'),
    Input('saa-backtested', 'data'),
)
def mark_completed_steps(data: dict | None, backtested: dict | None) -> tuple:
    """Check marks on the tabs of the complete steps; the backtest one when the allocation as it stands was
    backtested.
    """
    if data is None:
        raise PreventUpdate
    done = completed_steps(_allocation(data))
    done['backtest'] = backtested is not None and backtested == data
    return tuple(DONE_CLASS if done[k] else '' for k in STEPS)


@callback(
    Output('saa-allocation', 'data', allow_duplicate=True),
    Input('saa-name', 'value'),
    State('saa-allocation', 'data'),
    prevent_initial_call=True,
)
def edit_name(name: str | None, data: dict) -> dict:
    """Name of the allocation."""
    allocation = _allocation(data)
    allocation.name = (name or '').strip()
    return allocation.to_dict()


@callback(
    *[Output(i, 'value', allow_duplicate=True) for i in CLASS_INPUTS],
    Input('saa-preset', 'value'),
    prevent_initial_call=True,
)
def apply_preset(preset: str | None) -> tuple:
    """Class weights of a preset."""
    if preset is None:
        raise PreventUpdate
    return tuple(pct(PRESETS[preset].get(c)) for c in ASSET_CLASSES)


@callback(
    Output('saa-allocation', 'data', allow_duplicate=True),
    Output('saa-class-total', 'children'),
    Input({'type': 'saa-class', 'index': ALL}, 'value'),
    State('saa-allocation', 'data'),
    prevent_initial_call=True,
)
def edit_classes(values: list, data: dict) -> tuple:
    """Class weights, and their total (while typing)."""
    targets = {c: fraction(v) for c, v in zip(_ids(ctx.inputs_list[0]), values, strict=True)}
    allocation = set_class_targets(_allocation(data), targets)
    total = sum(targets.values())
    return allocation.to_dict(), total_text(total, f'Total {percent_text(total)}')


def splits_drawn(account_name: str, loaded, allocation: Allocation) -> dict:
    """What step 2 shows: the account, the allocation loaded, its classes with a weight and how they are divided (the
    weights of the sub-classes are updated in place).
    """
    classes = allocation.active_classes()
    return {'account': account_name, 'loaded': loaded, 'splits': {c: allocation.splits.get(c) for c in classes}}


@callback(
    Output('saa-splits', 'children'),
    Output('saa-splits-drawn', 'data'),
    Input('saa-tabs', 'active_tab'),
    Input('saa-loaded', 'data'),
    State('saa-allocation', 'data'),
    State('saa-account', 'value'),
    State('saa-splits-drawn', 'data'),
)
def draw_splits(active_tab: str, loaded, data: dict | None, account_name: str, drawn: dict | None) -> tuple:
    """Step 2: drawn as soon as an allocation is loaded (it is quick, so it shows at once), and again when it is
    shown after a change of the classes in step 1; otherwise kept as it is.
    """
    if data is None or (ctx.triggered_id == 'saa-tabs' and active_tab != 'splits'):
        raise PreventUpdate
    allocation = _allocation(data)
    needed = splits_drawn(account_name, loaded, allocation)
    if needed == drawn:
        raise PreventUpdate
    return splits_content(get_account(account_name), allocation), needed


@callback(
    Output('saa-allocation', 'data', allow_duplicate=True),
    Output({'type': 'saa-parts', 'index': ALL}, 'children'),
    Output('saa-splits-drawn', 'data', allow_duplicate=True),
    Input({'type': 'saa-split', 'index': ALL}, 'value'),
    State('saa-allocation', 'data'),
    State('saa-account', 'value'),
    State('saa-loaded', 'data'),
    prevent_initial_call=True,
)
def edit_splits(values: list, data: dict, account_name: str, loaded) -> tuple:
    """How the classes are divided; a new division shows its sub-classes, without weights (in place: the step is
    kept as it is when shown again).
    """
    allocation = _allocation(data)
    classes = _ids(ctx.inputs_list[0])
    for asset_class, split in zip(classes, values, strict=True):
        allocation = set_split(allocation, asset_class, None if split == NO_SPLIT else split)
    account = get_account(account_name)
    parts = [bucket_inputs(account, allocation, c) for c in classes]
    return allocation.to_dict(), parts, splits_drawn(account_name, loaded, allocation)


@callback(
    Output('saa-allocation', 'data', allow_duplicate=True),
    Output({'type': 'saa-parts-total', 'index': ALL}, 'children'),
    Input({'type': 'saa-part', 'index': ALL}, 'value'),
    State('saa-allocation', 'data'),
    prevent_initial_call=True,
)
def edit_parts(values: list, data: dict) -> tuple:
    """Weights of the sub-classes, and their total per class (while typing)."""
    allocation = _allocation(data)
    by_class: dict[str, dict[str, float]] = {}
    for key, value in zip(_ids(ctx.inputs_list[0]), values, strict=True):
        asset_class, part = parse_bucket_key(key)
        by_class.setdefault(asset_class, {})[part] = fraction(value)
    for asset_class, weights in by_class.items():
        allocation = set_bucket_weights(allocation, asset_class, weights)
    totals = [parts_total(allocation, c) for c in _ids(ctx.outputs_list[1])]
    return allocation.to_dict(), totals


def buckets_drawn(account_name: str, loaded, allocation: Allocation) -> dict:
    """What the cards of step 3 show: the account, the allocation loaded, its buckets and the instruments chosen for
    each (the other changes made in step 3 update the cards in place).
    """
    buckets = {
        bucket_key(c, b.value): [i.ticker for i in allocation.bucket_instruments(c, b.value)]
        for c in allocation.active_classes()
        for b in allocation.class_buckets(c)
    }
    return {'account': account_name, 'loaded': loaded, 'buckets': buckets}


@callback(
    Output('saa-buckets', 'children'),
    Output('saa-buckets-drawn', 'data'),
    Input('saa-tabs', 'active_tab'),
    Input('saa-loaded', 'data'),
    State('saa-allocation', 'data'),
    State('saa-account', 'value'),
    State('saa-filters', 'value'),
    State('saa-buckets-drawn', 'data'),
)
def draw_buckets(
    active_tab: str, loaded, data: dict | None, account_name: str, filters: list[str], drawn: dict | None
) -> tuple:
    """Step 3, drawn when it is shown, unless its cards were drawn for the same buckets (they are kept)."""
    if active_tab != 'instruments' or data is None:
        raise PreventUpdate
    allocation = _allocation(data)
    needed = buckets_drawn(account_name, loaded, allocation)
    if needed == drawn:
        raise PreventUpdate
    return bucket_cards(get_account(account_name), allocation, filters or []), needed


def _bucket_candidates(account_name: str, data: dict, key: str, filters: list[str] | None, search) -> tuple:
    """Candidates of a bucket and its selection (the chosen instruments)."""
    account, allocation = get_account(account_name), _allocation(data)
    filters = filters or []
    asset_class, bucket = parse_bucket_key(key)
    rows = candidate_rows(
        account, allocation, asset_class, bucket, 'currency' in filters, 'leveraged' in filters, search
    )
    return rows, {'ids': [i.ticker for i in allocation.bucket_instruments(asset_class, bucket)]}


# in the browser, once the rows are drawn (at first and after every change of the candidates): each column sized to its
# content, and the grid as wide as its columns plus its borders and vertical scroll bar, with no empty space on its
# right (set on the grid's element, so that the layout's style, unchanged, is not applied again)
clientside_callback(
    """
    async function (rows, id) {
        const api = await dash_ag_grid.getApiAsync(id);
        if (!api.saaFitWidth) {
            const element = document.getElementById(JSON.stringify({index: id.index, type: id.type}));
            const measure = () => {  // the grid as wide as its columns, whenever they are resized
                const columns = api.getColumnState().filter((c) => !c.hide);
                const width = columns.reduce((total, c) => total + c.width, 0);
                const bar = element && element.querySelector('.ag-body-vertical-scroll');
                if (element) { element.style.width = (width + (bar ? bar.offsetWidth : 0) + 2) + 'px'; }
            };
            api.saaFitWidth = () => api.autoSizeAllColumns();
            api.addEventListener('columnResized', (event) => { if (event.finished) { setTimeout(measure, 0); } });
            api.addEventListener('firstDataRendered', api.saaFitWidth);
            api.addEventListener('rowDataUpdated', () => setTimeout(api.saaFitWidth, 0));
            setTimeout(measure, 0);
        }
        setTimeout(api.saaFitWidth, 0);
        return window.dash_clientside.no_update;
    }
    """,
    Output({'type': 'saa-grid', 'index': MATCH}, 'className'),
    Input({'type': 'saa-grid', 'index': MATCH}, 'rowData'),
    State({'type': 'saa-grid', 'index': MATCH}, 'id'),
)


@callback(
    Output({'type': 'saa-grid', 'index': ALL}, 'rowData'),
    Output({'type': 'saa-grid', 'index': ALL}, 'selectedRows'),
    Input('saa-filters', 'value'),
    State({'type': 'saa-search', 'index': ALL}, 'value'),
    State('saa-allocation', 'data'),
    State('saa-account', 'value'),
    prevent_initial_call=True,
)
def filter_candidates(filters: list[str], searches: list, data: dict, account_name: str) -> tuple:
    """Candidates of every bucket after a change of the filters (the chosen ones stay)."""
    results = [
        _bucket_candidates(account_name, data, key, filters, search)
        for key, search in zip(_ids(ctx.states_list[0]), searches, strict=True)
    ]
    return [r for r, _ in results], [s for _, s in results]


@callback(
    Output({'type': 'saa-grid', 'index': MATCH}, 'rowData', allow_duplicate=True),
    Output({'type': 'saa-grid', 'index': MATCH}, 'selectedRows', allow_duplicate=True),
    Input({'type': 'saa-search', 'index': MATCH}, 'value'),
    State('saa-filters', 'value'),
    State('saa-allocation', 'data'),
    State('saa-account', 'value'),
    prevent_initial_call=True,
)
def search_candidates(search: str | None, filters: list[str], data: dict, account_name: str) -> tuple:
    """Candidates of one bucket matching its search (the chosen ones stay); the other buckets are left as they are."""
    return _bucket_candidates(account_name, data, ctx.inputs_list[0]['id']['index'], filters, search)


def _selected_tickers(selection) -> list[tuple[str, str | None]]:
    """(ticker, ISIN) of the selected rows of a grid (rows, or {'ids': [...]} before the grid reports its rows)."""
    if not selection:
        return []
    if isinstance(selection, dict):
        return [(t, None) for t in selection.get('ids', [])]
    return [(row['ticker'], row.get('isin')) for row in selection]


@callback(
    Output('saa-allocation', 'data', allow_duplicate=True),
    Output({'type': 'saa-chosen', 'index': ALL}, 'children'),
    Output('saa-buckets-drawn', 'data', allow_duplicate=True),
    Input({'type': 'saa-grid', 'index': ALL}, 'selectedRows'),
    State('saa-allocation', 'data'),
    State('saa-account', 'value'),
    State('saa-loaded', 'data'),
    prevent_initial_call=True,
)
def choose_instruments(selections: list, data: dict, account_name: str, loaded) -> tuple:
    """Instruments ticked in the candidates of each bucket (a changed choice starts from equal weights); the cards
    show them, so they are kept when the step is shown again.
    """
    allocation = _allocation(data)
    keys = _ids(ctx.inputs_list[0])
    for key, selection in zip(keys, selections, strict=True):
        asset_class, bucket = parse_bucket_key(key)
        known = {i.ticker: i.isin for i in allocation.instruments}
        chosen = [(t, isin or known.get(t)) for t, isin in _selected_tickers(selection)]
        allocation = set_bucket_selection(allocation, asset_class, bucket, chosen)
    chosen = [chosen_inputs(allocation, *parse_bucket_key(k)) for k in keys]
    return allocation.to_dict(), chosen, buckets_drawn(account_name, loaded, allocation)


@callback(
    Output('saa-allocation', 'data', allow_duplicate=True),
    Output({'type': 'saa-chosen-total', 'index': ALL}, 'children'),
    Input({'type': 'saa-weight', 'index': ALL}, 'value'),
    State('saa-allocation', 'data'),
    prevent_initial_call=True,
)
def edit_weights(values: list, data: dict) -> tuple:
    """Manual weights of the chosen instruments in their bucket, and their total per bucket (while typing)."""
    weights = {t: fraction(v) for t, v in zip(_ids(ctx.inputs_list[0]), values, strict=True)}
    allocation = set_instrument_weights(_allocation(data), weights)
    totals = [chosen_total(allocation, *parse_bucket_key(k)) for k in _ids(ctx.outputs_list[1])]
    return allocation.to_dict(), totals


@callback(
    Output('saa-allocation', 'data', allow_duplicate=True),
    Output('saa-manual-settings', 'style'),
    Output('saa-optimize-settings', 'style'),
    Output('saa-constraints', 'style'),
    Output({'type': 'saa-weight', 'index': ALL}, 'disabled'),
    Output({'type': 'saa-chosen-total', 'index': ALL}, 'children', allow_duplicate=True),
    Output('saa-max-vol', 'disabled'),
    Output('saa-target-vol', 'disabled'),
    Output('saa-max-vol-clear', 'disabled'),
    Output('saa-target-vol-clear', 'disabled'),
    *[Input(i, 'value') for i in SETTINGS_INPUTS],
    State('saa-allocation', 'data'),
    prevent_initial_call=True,
)
def edit_settings(
    mode,
    rebalancing,
    method,
    opt_freq,
    tolerance,
    sub_tolerance,
    max_weight,
    max_vol,
    target_vol,
    txn_prop,
    txn_fixed,
    txn_max,
    initial_capital,
    data: dict | None,
) -> tuple:
    """Weight mode, rebalancing and optimization settings; only the settings of the mode are shown, and the
    volatility constraints only apply to their method.
    """
    if data is None or mode is None:
        raise PreventUpdate

    def optional(value) -> float | None:
        return None if value in (None, '') or fraction(value) <= 0 else fraction(value)

    def tolerance_value(value) -> float | None:  # 0%: the exact target; blank: no constraint
        return None if value in (None, '') else fraction(value)

    allocation = _allocation(data)
    allocation.weight_mode = mode
    allocation.rebalancing_freq = rebalancing or allocation.rebalancing_freq
    settings = allocation.settings
    settings.method = AllocationStrats(method) if method else settings.method
    settings.optimization_freq = opt_freq or settings.optimization_freq
    settings.class_tolerance = tolerance_value(tolerance)
    settings.sub_class_tolerance = tolerance_value(sub_tolerance)
    settings.max_asset_exposure = optional(max_weight) or 1.0
    settings.max_vol = optional(max_vol)
    settings.target_vol = optional(target_vol)
    allocation.txn_cost_prop = fraction(txn_prop)
    allocation.txn_cost_fixed = 0.0 if txn_fixed in (None, '') else float(txn_fixed)
    allocation.txn_cost_max = None if txn_max in (None, '') or float(txn_max) <= 0 else float(txn_max)
    capital = parse_capital(initial_capital)
    if capital is not None:  # not a number: the capital unchanged (the box shows it again)
        allocation.initial_capital = capital
    optimized = mode == 'optimize'
    hidden = {'display': 'none'}
    totals = [chosen_total(allocation, *parse_bucket_key(k)) for k in _ids(ctx.outputs_list[5])]
    return (
        allocation.to_dict(),
        hidden if optimized else {},
        {'display': 'contents'} if optimized else hidden,
        {} if optimized else hidden,
        [optimized for _ in ctx.outputs_list[4]],
        totals,
        settings.method != AllocationStrats.MAX_SHARPE,
        settings.method != AllocationStrats.MAX_RET,
        settings.method != AllocationStrats.MAX_SHARPE,
        settings.method != AllocationStrats.MAX_RET,
    )


@callback(
    Output({'type': 'saa-overridden', 'index': ALL}, 'children'),
    Input('saa-mode', 'value'),
    Input({'type': 'saa-class', 'index': ALL}, 'value'),
    Input({'type': 'saa-part', 'index': ALL}, 'value'),
)
def show_overridden(mode: str | None, classes: list, parts: list) -> list[str]:
    """With optimized weights, the weights of steps 1 and 2 are only targets: a note next to each weight set says
    so.
    """
    weights = {
        item['id']['index']: item.get('value')
        for group in ctx.inputs_list[1:]
        for item in group
        if isinstance(item, dict)
    }
    optimized = mode == 'optimize'
    return [OVERRIDDEN if optimized and weights.get(o['id']['index']) else '' for o in ctx.outputs_list]


def tolerances_text(allocation: Allocation) -> str:
    """The constraints on the classes and sub-classes of an optimization, e.g. classes ±5%, sub-classes free."""
    settings = allocation.settings
    texts = []
    for label, tolerance, shown in [
        ('classes', settings.class_tolerance, True),
        ('sub-classes', settings.sub_class_tolerance, bool(allocation.splits)),
    ]:
        if shown:
            texts.append(f'{label} free' if tolerance is None else f'{label} ±{percent_text(tolerance)}')
    return ', '.join(texts)


# the buttons emptying the constraints (in the browser: no round trip)
for _control in CLEARABLE_INPUTS:
    clientside_callback(
        'function (n) { return n ? null : window.dash_clientside.no_update; }',
        Output(_control, 'value', allow_duplicate=True),
        Input(f'{_control}-clear', 'n_clicks'),
        prevent_initial_call=True,
    )


@callback(
    Output('saa-initial-capital', 'value', allow_duplicate=True),
    Input('saa-initial-capital', 'value'),
    State('saa-allocation', 'data'),
    prevent_initial_call=True,
)
def format_capital(text, data: dict | None):
    """The initial capital typed shown with its thousands separators (the allocation's, if it is not a number)."""
    capital = parse_capital(text)
    if capital is None:
        if data is None:
            raise PreventUpdate
        capital = _allocation(data).initial_capital
    formatted = capital_text(capital)
    if formatted == text:
        raise PreventUpdate
    return formatted


@callback(
    Output('saa-txn-currency', 'children'),
    Output('saa-cap-currency', 'children'),
    Output('saa-capital-currency', 'children'),
    Input('saa-account', 'value'),
)
def show_cost_currency(account_name: str | None) -> tuple[str, str, str]:
    """The currency of the fixed transaction costs, of their cap and of the initial capital: the account's."""
    currency = get_account(account_name).currency if account_name else ''
    return currency, currency, currency


@callback(Output('saa-summary', 'children'), Input('saa-allocation', 'data'))
def draw_summary(data: dict | None) -> list:
    """The allocation as it stands, and what keeps it from being backtested."""
    if data is None:
        raise PreventUpdate
    allocation = _allocation(data)
    rows = [
        html.Div(
            [html.Span(label), html.Span(weight, className='float-end')],
            style={'paddingLeft': f'{level}rem'},
            className='small' + (' fw-bold' if level == 0 else ''),
        )
        for level, label, weight in summary_rows(allocation)
    ]
    mode = 'Manual weights' if allocation.weight_mode == 'manual' else 'Optimized weights'
    detail = (
        f'rebalanced {REBALANCING_FREQ_LABELS[allocation.rebalancing_freq].lower()}'
        if allocation.weight_mode == 'manual'
        else f'{ALLOCATION_STRATS_LABELS[allocation.settings.method]}, '
        f'{OPTIMIZATION_FREQ_LABELS[allocation.settings.optimization_freq].lower()}, '
        f'{tolerances_text(allocation)}'
    )
    problems = allocation.problems()
    status = (
        [html.Div(p, className='text-warning small') for p in problems]
        if problems
        else [html.Div('Ready to backtest', className='text-success small')]
    )
    return [*rows, html.Hr(className='my-2'), html.Div(f'{mode}: {detail}', className='small mb-2'), *status]


@callback(
    Output('saa-status', 'children'),
    Output('saa-select', 'options', allow_duplicate=True),
    Output('saa-select', 'value', allow_duplicate=True),
    Input('saa-save', 'n_clicks'),
    State('saa-allocation', 'data'),
    State('saa-account', 'value'),
    prevent_initial_call=True,
)
def save(n_clicks, data: dict, account_name: str) -> tuple:
    """Save the allocation under its name (replacing the one with the same name)."""
    if not n_clicks:
        raise PreventUpdate
    allocation = _allocation(data)
    try:
        save_allocation(account_name, allocation)
    except ValueError as e:
        return html.Span(f'Not saved: {e}', className='text-danger'), no_update, no_update
    return f'Saved {time.strftime("%H:%M")}', _options(list_allocations(account_name)), allocation.name


@callback(
    Output('saa-delete-confirm', 'displayed'),
    Output('saa-delete-confirm', 'message'),
    Output('saa-status', 'children', allow_duplicate=True),
    Input('saa-delete', 'n_clicks'),
    State('saa-select', 'value'),
    State('saa-account', 'value'),
    prevent_initial_call=True,
)
def ask_delete(n_clicks, selected: str | None, account_name: str) -> tuple:
    """Ask for a confirmation before deleting the saved allocation shown and its saved backtest (nothing to delete for
    a new one).
    """
    if not n_clicks:
        raise PreventUpdate
    if selected in NOT_SAVED:
        return False, no_update, html.Span('Nothing to delete: this allocation is not saved', className='text-warning')
    backtest = ' and its saved backtest' if has_saved_backtest(get_account(account_name), selected) else ''
    return True, f'Delete the allocation "{selected}" of {account_name}{backtest}?\n\nThis cannot be undone.', None


@callback(
    Output('saa-status', 'children', allow_duplicate=True),
    Output('saa-select', 'value', allow_duplicate=True),
    Input('saa-delete-confirm', 'submit_n_clicks'),
    State('saa-select', 'value'),
    State('saa-account', 'value'),
    prevent_initial_call=True,
)
def delete(submitted, selected: str | None, account_name: str) -> tuple:
    """Delete the saved allocation shown and its saved backtest once confirmed (then a new one is shown)."""
    if not submitted or selected in NOT_SAVED:
        raise PreventUpdate
    delete_allocation(account_name, selected)
    removed = delete_saved_backtest(get_account(account_name), selected)
    return f'Deleted {selected}' + (' and its backtest' if removed else ''), NEW


@callback(Output('saa-delete', 'disabled'), Input('saa-select', 'value'))
def enable_delete(selected: str | None) -> bool:
    """Delete only a saved allocation (not a new one, nor the benchmark loaded)."""
    return selected in NOT_SAVED


@callback(Output('saa-benchmark', 'disabled'), Input('saa-allocation', 'data'))
def enable_benchmark(data: dict | None) -> bool:
    """Set as benchmark only with manual weights, all of them set."""
    return data is None or not can_be_benchmark(_allocation(data))


@callback(
    Output('saa-benchmark-confirm', 'displayed'),
    Output('saa-benchmark-confirm', 'message'),
    Input('saa-benchmark', 'n_clicks'),
    State('saa-allocation', 'data'),
    State('saa-account', 'value'),
    prevent_initial_call=True,
)
def ask_benchmark(n_clicks, data: dict, account_name: str) -> tuple:
    """Ask for a confirmation before replacing the benchmark of the account, showing the current one and the new one."""
    if not n_clicks:
        raise PreventUpdate
    allocation = _allocation(data)
    try:
        current = account_benchmark(get_account(account_name)).describe()
    except ValueError:
        current = 'none'
    new = benchmark_from_allocation(allocation).describe()
    name = f' "{allocation.name}"' if allocation.name else ''
    message = (
        f'Use the allocation{name} as the benchmark of {account_name}?\n\n'
        f'Current benchmark: {current}\n\nNew benchmark: {new}\n\n'
        'The benchmark backtest is computed again; the Portfolio page and the comparisons use the new benchmark.'
    )
    return True, message


@callback(
    Output('saa-status', 'children', allow_duplicate=True),
    Output('saa-backtest-version', 'data', allow_duplicate=True),
    Input('saa-benchmark-confirm', 'submit_n_clicks'),
    State('saa-allocation', 'data'),
    State('saa-account', 'value'),
    prevent_initial_call=True,
)
def set_benchmark(submitted, data: dict, account_name: str) -> tuple:
    """Save the allocation as the benchmark of the account once confirmed, and compute the benchmark backtest again
    (the backtest tab is redrawn against it).
    """
    allocation = _allocation(data)
    if not submitted or not can_be_benchmark(allocation):
        raise PreventUpdate
    account = get_account(account_name)
    try:
        save_benchmark(account_name, benchmark_from_allocation(allocation))
    except ValueError as e:
        return html.Span(f'Benchmark not set: {e}', className='text-danger'), no_update
    try:
        with user_download():
            refresh_benchmark(account)
    except FileNotFoundError:  # the account has no saved backtest yet: computed at its first Update
        return f'Benchmark set {time.strftime("%H:%M")} (computed at the next Update)', time.time()
    except Exception as e:  # e.g. no connection to Yahoo Finance: the new benchmark is saved anyway
        logger.exception('Backtest of the new benchmark of %s failed', account_name)
        return html.Span(f'Benchmark set, but not computed: {e}', className='text-warning'), time.time()
    return f'Benchmark set {time.strftime("%H:%M")}', time.time()


@callback(Output('saa-price-status', 'children'), Input('saa-price-status-interval', 'n_intervals'))
def show_price_status(n_intervals) -> str:
    """State of the background update of the prices, refreshed every few seconds."""
    return status_text(UPDATER.status)


def backtest_tickers(account: Account, allocation: Allocation) -> list[str]:
    """The listings a backtest of the allocation uses: its instruments, and the benchmark's it is compared with."""
    try:
        benchmark = [c.ticker for c in account_benchmark(account).components if c.ticker]
    except ValueError:  # no benchmark
        benchmark = []
    return list(dict.fromkeys([i.ticker for i in allocation.active_instruments()] + benchmark))


@callback(
    Output('saa-update-confirm', 'displayed'),
    Output('saa-update-confirm', 'message'),
    Output('saa-run-request', 'data'),
    Input('saa-run', 'n_clicks'),
    State('saa-allocation', 'data'),
    State('saa-account', 'value'),
    prevent_initial_call=True,
)
def prepare_backtest(n_clicks, data: dict, account_name: str) -> tuple:
    """Before a backtest: if prices of a later final trading day should be available for its listings, ask whether
    to download them first (not for those already downloaded since those prices were final); otherwise run it at once.
    """
    if not n_clicks:
        raise PreventUpdate
    tickers = backtest_tickers(get_account(account_name), _allocation(data))
    due = due_listings(tickers, skip_downloaded=True)
    if not due:
        return False, no_update, time.time()
    lines = '\n'.join(f'  {t}: last stored {d:%a %d %b}' if d else f'  {t}: no prices stored' for t, d in due.items())
    message = (
        f'New prices should be available for {len(due)} of the {len(tickers)} instruments of the backtest '
        f'(latest final trading day: {latest_final_day():%a %d %b}):\n{lines}\n\n'
        'Download them before the backtest?\n(Cancel: backtest with the prices stored now.)'
    )
    return True, message, no_update


@callback(
    Output('saa-backtest-version', 'data'),
    Output('saa-backtested', 'data', allow_duplicate=True),
    Output('saa-run-status', 'children'),
    Input('saa-run-request', 'data'),
    Input('saa-update-confirm', 'submit_n_clicks'),
    Input('saa-update-confirm', 'cancel_n_clicks'),
    State('saa-allocation', 'data'),
    State('saa-account', 'value'),
    running=[(Output('saa-run', 'disabled'), True, False)],  # no second click while it runs
    prevent_initial_call=True,
)
def run_backtest(request, submitted, cancelled, data: dict, account_name: str) -> tuple:
    """Backtest the allocation as it stands (saved under its name), after downloading the new prices of its listings
    if asked; the new version redraws the figures.
    """
    if ctx.triggered_id is None or not ctx.triggered[0]['value']:
        raise PreventUpdate
    account, allocation = get_account(account_name), _allocation(data)
    note = ''
    if ctx.triggered_id == 'saa-update-confirm' and ctx.triggered[0]['prop_id'].endswith('submit_n_clicks'):
        due = list(due_listings(backtest_tickers(account, allocation), skip_downloaded=True))
        with user_download():
            update_listings(due)
        still = list(due_listings(due))
        note = f', prices of {len(due) - len(still)} of {len(due)} instruments updated'
        if still:
            note += f' (none yet for {", ".join(still)})'
    try:
        result = backtest_allocation(account, allocation)
    except ValueError as e:
        return no_update, no_update, html.Span(f'Not run: {e}{note}', className='text-danger')
    saved_backtest(account, allocation.name)  # its comparison with the benchmark and the portfolio, saved with it
    failed = f', {len(result.failed_dates)} optimizations failed' if result.failed_dates else ''
    return time.time(), data, f'Backtested {time.strftime("%H:%M")}{note}{failed}'


# STEP 4: the saved backtest, drawn when its tab is shown (after a run or a change of allocation too)
BACKTEST_TRIGGERS = (
    Input('saa-tabs', 'active_tab'),
    Input('saa-backtest-version', 'data'),
    Input('saa-loaded', 'data'),
)
BACKTEST_STATES = (State('saa-allocation', 'data'), State('saa-account', 'value'))


def shown_backtest(active_tab: str, data: dict | None, account_name: str) -> tuple[Allocation, SavedBacktest | None]:
    """The allocation and its saved backtest (None if it has none) when step 4 is shown; no update otherwise."""
    if active_tab != 'backtest' or data is None:
        raise PreventUpdate
    allocation = _allocation(data)
    backtest = saved_backtest(get_account(account_name), allocation.name) if allocation.name else None
    return allocation, backtest


@callback(
    Output('saa-metrics', 'children'),
    Output('saa-backtest-info', 'children'),
    *BACKTEST_TRIGGERS,
    *BACKTEST_STATES,
)
def draw_backtest(active_tab: str, version, loaded, data: dict | None, account_name: str) -> tuple:
    """Step 4: when and how the saved backtest of the allocation was computed, and the metrics of the comparison."""
    allocation, backtest = shown_backtest(active_tab, data, account_name)
    if backtest is None:
        return None, dbc.Alert('No backtest of this allocation yet: press "Run backtest".', color='info')
    computed = f'{datetime.fromtimestamp(backtest.saved_at):%Y-%m-%d %H:%M}' if backtest.saved_at else 'unknown'
    start, end = backtest.weights.index[0], backtest.navs.index[-1]
    compared = backtest.navs.index[0]
    comparison = (
        f' Compared with the benchmark and the portfolio from {compared:%Y-%m-%d}, the first day all three have data'
        ' (each from 0% that day).'
        if compared > start
        else ''
    )
    currency = get_account(account_name).currency
    fixed = (
        f' plus {allocation.txn_cost_fixed:,.2f} {currency} per instrument traded' if allocation.txn_cost_fixed else ''
    )
    if allocation.txn_cost_max is not None:
        fixed += f', at most {allocation.txn_cost_max:,.2f} {currency} per instrument traded'
    info = html.Div(
        f'Backtest computed on {computed}, from {start:%Y-%m-%d} to {end:%Y-%m-%d} (in the account currency,'
        f' starting with {allocation.initial_capital:,.0f} {currency}, transaction costs'
        f' {allocation.txn_cost_prop:.2%} of each trade{fixed}). {start_text(backtest)}{comparison}'
        ' Run it again after changing the allocation.',
        className='small text-muted',
    )
    shown = shown_order(backtest.metrics)
    tables = {metrics_label(backtest, k, allocation.name): backtest.metrics[k] for k in shown}
    return metrics_table(tables, currency=currency), info


@callback(
    Output('saa-fig-navs', 'figure'),
    Output(window_id('saa-fig-navs'), 'options'),
    Output(window_id('saa-fig-navs'), 'value'),
    *BACKTEST_TRIGGERS,
    Input(window_id('saa-fig-navs'), 'value'),
    *BACKTEST_STATES,
)
def draw_backtest_returns(active_tab: str, version, loaded, window: str | None, data: dict | None, account_name: str):
    """Step 4: the cumulative returns of the allocation, the benchmark and the portfolio over the selected window."""
    allocation, backtest = shown_backtest(active_tab, data, account_name)
    if backtest is None:
        return get_fig_empty(), [], no_update
    shown, options, value = window_choice(window, backtest.navs.index)
    fig = get_fig_saa_navs(backtest, allocation.name, shown)
    return with_ui_revision(fig, account_name, allocation.name, shown), options, value


@callback(
    Output('saa-fig-weights', 'figure'),
    Output(window_id('saa-fig-weights'), 'options'),
    Output(window_id('saa-fig-weights'), 'value'),
    *BACKTEST_TRIGGERS,
    Input(window_id('saa-fig-weights'), 'value'),
    *BACKTEST_STATES,
)
def draw_backtest_weights(active_tab: str, version, loaded, window: str | None, data: dict | None, account_name: str):
    """Step 4: the historical weights of the allocation over the selected window."""
    allocation, backtest = shown_backtest(active_tab, data, account_name)
    if backtest is None:
        return get_fig_empty(), [], no_update
    shown, options, value = window_choice(window, saa_monthly_weights(backtest).index)
    # the instruments of the allocation at 0% too (e.g. left out by its optimization)
    fig = get_fig_saa_weights(backtest, shown, [i.ticker for i in allocation.active_instruments()])
    return with_ui_revision(fig, account_name, allocation.name, shown), options, value
