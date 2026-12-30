"""Alerts page: the switch of the price alert monitor and its status, the watchlist with its 3, 6 and 12-month lows and
highs, and the latest alerts.
"""

import re
from datetime import date, datetime

import dash_bootstrap_components as dbc
import pandas as pd
from dash import ALL, Input, Output, State, callback, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate

from portfolio_manager.alerts.monitor import (
    MARKET_CLOSE,
    MARKET_OPEN,
    MARKET_TIME_ZONE,
    MONITOR_COMMAND,
    POLL_EVERY,
    SWITCH_CHECK,
    alert_message,
    awake_hours,
    market_open,
    monitor_running,
    next_opening,
    wake_time,
)
from portfolio_manager.alerts.rules import WINDOW_MONTHS
from portfolio_manager.alerts.telegram import TELEGRAM_FILE, TelegramError, send_message, telegram_configured
from portfolio_manager.alerts.watchlist import portfolio_instruments, watch_listing, watchlist_bands
from portfolio_manager.analytics.price_updates import user_download
from portfolio_manager.config.accounts import list_accounts
from portfolio_manager.market_data.history import listing_currencies
from portfolio_manager.storage.queries import (
    query_alert_monitor_on,
    query_alert_monitor_status,
    query_price_alerts,
    query_watchlist,
    remove_from_watchlist,
    save_alert_monitor_on,
    search_yahoo_finance_instruments,
)
from portfolio_manager.utils.logs import hide_secrets

STATUS_REFRESH = 30_000  # milliseconds between two refreshes of the status and of the latest alerts
LATEST_ALERTS = 20
TEST_MESSAGE = 'Portfolio Manager: test message of the price alerts'
OWN_CURRENCY = 'own'  # value of the currency choice: the listing's own currency
DEFAULT_CURRENCY = 'CHF'  # of a typed listing, if an account has it
# names of the exchanges of Yahoo Finance listings (Yahoo's codes), in the search of the watchlist
EXCHANGES = {
    'EBS': 'SIX', 'AMS': 'Amsterdam', 'MIL': 'Milan', 'LSE': 'London', 'GER': 'Xetra', 'FRA': 'Frankfurt',
    'PAR': 'Paris', 'BRU': 'Brussels', 'MCE': 'Madrid', 'STU': 'Stuttgart', 'MUN': 'Munich', 'DUS': 'Düsseldorf',
    'BER': 'Berlin', 'HAM': 'Hamburg', 'VIE': 'Vienna', 'NYQ': 'NYSE', 'NMS': 'Nasdaq', 'NGM': 'Nasdaq',
    'PCX': 'NYSE Arca', 'ASE': 'NYSE American', 'BTS': 'Cboe', 'TOR': 'Toronto', 'ASX': 'ASX',
}  # fmt: skip
TICKER_TEXT = re.compile(r'^[A-Za-z0-9^][A-Za-z0-9.\-=^]*$')  # typed text that can be a Yahoo ticker


def number(value) -> str:
    """A price as text (empty if unknown)."""
    return '' if value is None or pd.isna(value) else f'{value:,.2f}'


def monitor_label(on: bool) -> str:
    """The label left of the switch."""
    return f'Monitor status: {"enabled" if on else "disabled"}'


def status_text() -> list:
    """What the enabled monitor is doing, as it recorded it, in a few lines (none while disabled)."""
    if not query_alert_monitor_on():
        return []
    status = query_alert_monitor_status()
    now = datetime.now(MARKET_TIME_ZONE)
    if not monitor_running(status, now.replace(tzinfo=None)):
        return [
            html.Div(
                [
                    'The monitor is not running: it starts when you log in to Windows (scheduled task), or run ',
                    html.Code(MONITOR_COMMAND),
                    ' in the project folder.',
                ],
                className='text-danger',
            )
        ]
    if not market_open(now) and awake_hours(now):
        lines = [f'Markets open at {MARKET_OPEN:%H:%M}: the computer is kept awake from {wake_time():%H:%M}.']
    elif market_open(now):
        if status['keeping_awake']:
            awake = 'the computer is kept awake'
        else:
            awake = f'the computer is kept awake from the next check (within {minutes(SWITCH_CHECK)})'
        lines = [f'Markets open: prices checked every {minutes(POLL_EVERY)}, {awake}.']
    else:
        opening = f'{next_opening(now):%a %d %b at %H:%M}'
        lines = [
            f'Markets closed: checks resume on {opening}; the computer may go into sleep mode (it is woken at '
            f'{wake_time():%H:%M} on weekdays, from sleep only).'
        ]
    if status['last_poll'] is not None:
        lines.append(f'Last check {status["last_poll"]:%a %d %b %H:%M}: {status["prices"]} prices of today.')
    if status['stale']:
        lines.append(f'Not checked, closes not up to date yet: {status["stale"].replace(",", ", ")}.')
    if status['last_error']:
        lines.append(f'Error: {status["last_error"]}')
    return [html.Div(line, className='text-danger' if line.startswith('Error') else None) for line in lines]


def minutes(duration) -> str:
    """A duration in minutes, as text, e.g. '5 minutes'."""
    count = int(duration.total_seconds() // 60)
    return f'{count} minute' if count == 1 else f'{count} minutes'


def watchlist_table() -> html.Table | html.Div:
    """The entries of the watchlist (a listing in the currency of its alerts), with their last close and each window's
    lowest and highest close in that currency.
    """
    bands = watchlist_bands(date.today())
    if bands.empty:
        return html.Div('No instruments yet: add a Yahoo Finance ticker above.', className='text-muted')
    windows = sorted(WINDOW_MONTHS)
    header = html.Tr(
        [html.Th(t) for t in ['Ticker', 'Name', 'Alerts in', 'Last close']]
        + [html.Th(f'{m}-month low / high') for m in windows]
        + [html.Th('')]
    )
    rows = []
    for _, row in bands.iterrows():
        last = number(row['last_close']) if not pd.isna(row['last_close']) else ''
        day = f' ({row["last_day"]:%d %b})' if not pd.isna(row['last_day']) else ''
        quoted = row['listing_currency']
        currency = row['currency'] + (f' (quoted in {quoted})' if quoted and quoted != row['currency'] else '')
        cells = [html.Td(row['ticker']), html.Td(row['name']), html.Td(currency), html.Td(last + day)]
        for months in windows:
            low, high = row[f'low_{months}m'], row[f'high_{months}m']
            cells.append(html.Td(f'{number(low)} / {number(high)}' if not pd.isna(low) else 'history too short'))
        button_id = {'type': 'alerts-remove', 'ticker': row['ticker'], 'currency': row['currency']}
        rows.append(html.Tr(cells + [html.Td(dbc.Button('Remove', id=button_id, size='sm', color='link'))]))
    return html.Table([html.Thead(header), html.Tbody(rows)], className='metrics-table')


def missing_entries(instruments: pd.DataFrame, watched: set) -> pd.Series:
    """The watchlist entries (listing, currency) each portfolio instrument still misses."""
    return pd.Series(
        [
            [(t, c) for c in currencies if (t, c) not in watched] if t else []
            for t, currencies in zip(instruments['ticker'], instruments['currencies'], strict=True)
        ],
        index=instruments.index,
        dtype=object,
    )


def portfolio_table() -> html.Div:
    """The instruments of the portfolios (held, then formerly held), with the currencies of their alerts (the base
    currencies of the accounts holding them) and an Add button while the watchlist misses one; above them, the buttons
    adding every held one, or all of them.
    """
    instruments = portfolio_instruments()
    if instruments.empty:
        return html.Div('No instruments in the portfolios yet.', className='text-muted')
    missing = missing_entries(instruments, set(query_watchlist()))
    header = html.Tr(
        [html.Th(t) for t in ['Symbol', 'Name', 'Yahoo listing', 'Held in', 'Formerly in', 'Alerts in', '']]
    )
    rows = []
    for index, row in instruments.iterrows():
        ticker = row['ticker']
        if not ticker:
            action = html.Span('no Yahoo listing', className='text-muted')
        elif not missing[index]:
            action = html.Span('✓ in the watchlist', className='text-success')
        else:
            currencies = ','.join(c for _, c in missing[index])
            button_id = {'type': 'alerts-watch', 'ticker': ticker, 'currencies': currencies}
            action = dbc.Button('Add', id=button_id, size='sm', color='link')
        cells = [
            row['symbol'], row['name'], ticker, ', '.join(row['held_in']), ', '.join(row['formerly_in']),
            ', '.join(row['currencies']),
        ]  # fmt: skip
        rows.append(html.Tr([html.Td(c) for c in cells] + [html.Td(action)]))
    held = instruments['held_in'].map(bool)
    count_held, count_all = int(missing[held].map(len).sum()), int(missing.map(len).sum())
    buttons = html.Div(
        [
            dbc.Button(
                f'Add all held ({count_held})', id='alerts-watch-held', size='sm', color='secondary',
                disabled=not count_held, className='me-2',
            ),
            dbc.Button(
                f'Add all ({count_all})', id='alerts-watch-all', size='sm', color='secondary', disabled=not count_all
            ),
        ],
        className='mb-2',
    )  # fmt: skip
    return html.Div([buttons, html.Table([html.Thead(header), html.Tbody(rows)], className='metrics-table')])


def portfolio_entries(held_only: bool) -> list[tuple[str, str]]:
    """The watchlist entries (listing, currency) the portfolio instruments still miss (held only, or all)."""
    instruments = portfolio_instruments()
    if instruments.empty:
        return []
    if held_only:
        instruments = instruments[instruments['held_in'].map(bool)]
    return [entry for entries in missing_entries(instruments, set(query_watchlist())) for entry in entries]


def currency_options() -> list[dict]:
    """The currencies a typed listing can be watched in: the base currencies of the accounts, or its own."""
    currencies = sorted({a.currency for a in list_accounts() if a.currency is not None})
    return [{'label': c, 'value': c} for c in currencies] + [{'label': 'its own currency', 'value': OWN_CURRENCY}]


def default_currency(options: list[dict]) -> str:
    """The currency offered first for a typed listing: DEFAULT_CURRENCY if an account has it, else the first one."""
    values = [o['value'] for o in options]
    return DEFAULT_CURRENCY if DEFAULT_CURRENCY in values else values[0]


def alerts_table() -> html.Table | html.Div:
    """The latest alerts, from the latest, with when they were sent."""
    alerts = query_price_alerts(limit=LATEST_ALERTS)
    if not alerts:
        return html.Div('No alerts yet.', className='text-muted')
    header = html.Tr([html.Th('Alert'), html.Th('Sent')])
    rows = [
        html.Tr(
            [
                html.Td(alert_message(breach).replace('\n', ': ')),
                html.Td(f'{sent:%d %b %H:%M}' if sent is not None else 'not yet'),
            ]
        )
        for breach, sent in alerts
    ]
    return html.Table([html.Thead(header), html.Tbody(rows)], className='metrics-table')


def setup_instructions() -> html.Details:
    """How to create the Telegram bot and its settings file; open until the file exists."""
    example = '{"bot_token": "123456789:AA...", "chat_id": "987654321"}'
    steps = [
        html.Li(
            [
                'In Telegram, open a chat with ',
                html.B('@BotFather'),
                ', send ',
                html.Code('/newbot'),
                ' and follow the steps (a name, then a username ending in "bot"). It replies with the bot token, e.g. ',
                html.Code('123456789:AA...'),
                ': keep it secret, it controls the bot.',
            ]
        ),
        html.Li(
            [
                'Open the chat with your new bot (the t.me link in the reply of BotFather), press ',
                html.B('Start'),
                ' at the bottom, then send it any message, e.g. "hi".',
            ]
        ),
        html.Li(
            [
                'In a browser, open ',
                html.Code('https://api.telegram.org/bot<token>/getUpdates'),
                ' with your token in place of <token>, and note the number after ',
                html.Code('"chat":{"id":'),
                ': your chat id. If the page shows only ',
                html.Code('{"ok":true,"result":[]}'),
                ', the bot has no message yet (Telegram keeps them 24 hours): send it another one and reload.',
            ]
        ),
        html.Li(
            [
                'In the ',
                html.Code('credentials'),
                ' folder of the project, create the file ',
                html.Code(TELEGRAM_FILE),
                ' with your token and chat id:',
                html.Pre(example, className='mt-1 mb-0'),
            ]
        ),
        html.Li(['Press ', html.B('Send test message'), ': the message should arrive in the chat with the bot.']),
    ]
    configured = telegram_configured()
    title = 'Setting up Telegram' + (' (done: the bot settings file exists)' if configured else '')
    return html.Details(
        [
            html.Summary(html.B(title)),
            html.Ol(steps, className='mt-2 mb-0'),
            html.Div(  # aligned with the text of the steps
                [
                    dbc.Button('Send test message', id='alerts-test', color='secondary', size='sm'),
                    html.Span(id='alerts-test-result', className='text-muted ms-3'),
                ],
                className='d-flex align-items-center mt-3 ps-4',
            ),
        ],
        open=not configured,
        className='mb-4',
    )


# DASHBOARD
def build_content_alerts() -> html.Div:
    """Layout of the Alerts page."""
    windows = ', '.join(str(m) for m in sorted(WINDOW_MONTHS))
    on = query_alert_monitor_on()
    return html.Div(
        dbc.Card(
            dbc.CardBody(
                [
                    html.H4('Price alerts'),
                    html.Div(
                        f'A Telegram message when the price of an instrument of the watchlist reaches its lowest or '
                        f'highest close of the last {windows} months (the longest window reached; closes adjusted for '
                        f'distributions, so that a distributing fund is compared with its past on equal terms). '
                        f'Prices are checked '
                        f'on weekdays from {MARKET_OPEN:%H:%M} to {MARKET_CLOSE:%H:%M} (Zurich time) by the monitor, '
                        f'a background process of its own (the dashboard may be closed); meanwhile the computer is '
                        f'kept awake.',
                        className='text-muted mb-3',
                    ),
                    dbc.Row(
                        [
                            dbc.Col(
                                html.Div(
                                    [
                                        html.Span(monitor_label(on), id='alerts-monitor-label', className='me-3'),
                                        dbc.Switch(id='alerts-monitor-switch', value=on, className='mb-0'),
                                    ],
                                    className='d-flex align-items-center',
                                ),
                                width=3,
                            ),
                            dbc.Col(html.Div(status_text(), id='alerts-status'), width=9),
                        ],
                        className='mb-4',
                    ),
                    setup_instructions(),
                    html.H5('Watchlist'),
                    dbc.Row(
                        [
                            dbc.Col(
                                dcc.Dropdown(
                                    id='alerts-new-ticker',
                                    placeholder='Search: ticker, Degiro symbol, ISIN or name',
                                    options=[],
                                    searchable=True,
                                    clearable=True,
                                ),
                                width=4,
                            ),
                            dbc.Col(
                                dbc.InputGroup(
                                    [
                                        dbc.InputGroupText('alerts in'),
                                        dbc.Select(
                                            id='alerts-new-currency',
                                            options=currency_options(),
                                            value=default_currency(currency_options()),
                                            style={'width': 'auto', 'flex': '0 0 auto'},  # as wide as its entries
                                        ),
                                    ]
                                ),
                                width='auto',
                            ),
                            dbc.Col(dbc.Button('Add', id='alerts-add', color='primary'), width='auto'),
                            dbc.Col(html.Div(id='alerts-add-result', className='text-muted'), width=6),
                        ],
                        className='mb-2',
                        align='center',
                    ),
                    loading_table('alerts-watchlist', watchlist_table()),
                    html.Details(
                        [
                            html.Summary(html.B('Add from the portfolios')),
                            html.Div(
                                'The instruments held, then those held before, in every connected account.',
                                className='text-muted mt-2 mb-2',
                            ),
                            loading_table('alerts-portfolio', portfolio_table()),
                        ],
                        open=True,
                        className='mt-4',
                    ),
                    html.H5('Latest alerts', className='mt-4'),
                    html.Div(alerts_table(), id='alerts-latest'),
                    dcc.Interval(id='alerts-refresh', interval=STATUS_REFRESH),
                ]
            ),
            color='dark',
        )
    )


def loading_table(component_id: str, table) -> dcc.Loading:
    """A table with a spinner while it is redrawn."""
    return dcc.Loading(html.Div(table, id=component_id), type='default')


@callback(
    Output('alerts-monitor-label', 'children'),
    Output('alerts-status', 'children'),
    Output('alerts-latest', 'children'),
    Input('alerts-monitor-switch', 'value'),
    Input('alerts-refresh', 'n_intervals'),
    prevent_initial_call=True,
)
def update_monitor(on: bool, n_intervals) -> tuple[str, list, html.Table | html.Div]:
    """Switch the monitor when the switch changes; refresh its status and the latest alerts."""
    if ctx.triggered_id == 'alerts-monitor-switch' and bool(on) != query_alert_monitor_on():
        save_alert_monitor_on(bool(on))  # the monitor acts on it within SWITCH_CHECK
    return monitor_label(query_alert_monitor_on()), status_text(), alerts_table()


@callback(
    Output('alerts-watchlist', 'children'),
    Output('alerts-portfolio', 'children'),
    Output('alerts-add-result', 'children'),
    Output('alerts-new-ticker', 'value'),
    Input('alerts-add', 'n_clicks'),
    Input({'type': 'alerts-remove', 'ticker': ALL, 'currency': ALL}, 'n_clicks'),  # the keys of the buttons' ids
    Input({'type': 'alerts-watch', 'ticker': ALL, 'currencies': ALL}, 'n_clicks'),
    Input('alerts-watch-held', 'n_clicks'),
    Input('alerts-watch-all', 'n_clicks'),
    State('alerts-new-ticker', 'value'),
    State('alerts-new-currency', 'value'),
    prevent_initial_call=True,
)
def update_watchlist(n_add, n_remove, n_watch, n_held, n_all, ticker: str | None, currency: str | None):
    """Add the entered listing or portfolio listings (their history downloaded first) or remove one, then redraw the
    watchlist and the portfolio instruments.
    """
    if not ctx.triggered or not ctx.triggered[0]['value']:  # a button just drawn, not clicked
        return no_update, no_update, no_update, no_update
    trigger = ctx.triggered_id
    if isinstance(trigger, dict) and trigger['type'] == 'alerts-remove':
        remove_from_watchlist(trigger['ticker'], trigger['currency'])
        return watchlist_table(), portfolio_table(), f'{trigger["ticker"]} ({trigger["currency"]}) removed', no_update
    if isinstance(trigger, dict) or trigger in ('alerts-watch-held', 'alerts-watch-all'):
        if isinstance(trigger, dict):
            entries = [(trigger['ticker'], c) for c in trigger['currencies'].split(',')]
        else:
            entries = portfolio_entries(held_only=trigger == 'alerts-watch-held')
        with user_download():
            errors = [e for e in (watch_listing(t, c) for t, c in entries) if e is not None]
        added = len(entries) - len(errors)
        parts = errors
        if added:
            first = f'{entries[0][0]} ({entries[0][1]}) added'
            parts = [first if len(entries) == 1 else f'{added} added', *errors]
        message = '; '.join(parts)
        return watchlist_table(), portfolio_table(), message, no_update
    if not ticker:
        return no_update, no_update, 'Search for an instrument first', no_update
    with user_download():
        error = watch_listing(ticker, None if currency in (None, OWN_CURRENCY) else currency)
    if error is not None:
        return no_update, no_update, error, no_update
    return watchlist_table(), portfolio_table(), f'{ticker.strip().upper()} added', None


def search_options(text: str) -> list[dict]:
    """The listings matching a typed text (search_yahoo_finance_instruments), as options of the search: ticker, name,
    exchange and currency of its prices; a text that can be a ticker but starts no stored ticker gets an option to look
    it up on Yahoo Finance (its history downloaded when it is added).
    """
    found = search_yahoo_finance_instruments(text)
    currencies = listing_currencies(found['ticker'].tolist())  # corrected where Yahoo reports a wrong one
    options = []
    for r in found.itertuples():
        place = [EXCHANGES.get(r.exchange, r.exchange) if isinstance(r.exchange, str) else None,
                 currencies.get(r.ticker)]  # fmt: skip
        place = ', '.join(p for p in place if p)
        label = (
            r.ticker + (f': {r.name}' if isinstance(r.name, str) and r.name else '') + (f' ({place})' if place else '')
        )
        # the dropdown filters the options while typing: let it match what the search matched
        options.append({'label': label, 'value': r.ticker, 'search': ' '.join([text, label, str(r.isin)])})
    typed = text.strip().upper()
    if TICKER_TEXT.match(typed) and not any(t.upper().startswith(typed) for t in found['ticker']):
        options.append({'label': f'{typed}: look it up on Yahoo Finance', 'value': typed, 'search': text})
    return options


@callback(
    Output('alerts-new-ticker', 'options'),
    Input('alerts-new-ticker', 'search_value'),
    State('alerts-new-ticker', 'value'),
    State('alerts-new-ticker', 'options'),
    prevent_initial_call=True,
)
def search_listings(text: str | None, value: str | None, options: list | None) -> list:
    """List the listings matching the typed text; the picked one stays among them."""
    if not text or not text.strip():
        raise PreventUpdate  # keep the options, so that the picked listing stays displayed
    new_options = search_options(text)
    if value is not None and value not in [o['value'] for o in new_options]:
        new_options += [o for o in (options or []) if o['value'] == value]
    return new_options


@callback(
    Output('alerts-test-result', 'children'),
    Input('alerts-test', 'n_clicks'),
    prevent_initial_call=True,
)
def send_test_message(n_clicks) -> str:
    """Send a test message to the Telegram chat."""
    try:
        send_message(TEST_MESSAGE)
    except TelegramError as e:
        return str(e)
    except Exception as e:  # e.g. an unreadable settings file
        return hide_secrets(f'Not sent: {e}')
    return f'Sent at {datetime.now():%H:%M:%S}'
