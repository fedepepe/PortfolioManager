# The countries of the funds from justETF (no network: answers shaped like justETF's pages), their refresh, and the
# geography allocation of the Portfolio page (the issuers' lists: test_fund_issuers.py)
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest
import requests

import portfolio_manager.analytics.price_updates as price_updates
import portfolio_manager.storage.queries as sql
from portfolio_manager.analytics.countries import OTHER_COUNTRIES, country_region, isin_country
from portfolio_manager.dashboard.portfolio_data import (
    UNKNOWN,
    breakdown,
    geography,
    group_smallest,
    holdings_by_country,
)
from portfolio_manager.market_data import fund_countries
from portfolio_manager.market_data.justetf import (
    PROFILE_URL,
    FundCountries,
    complete,
    fetch_fund_countries,
    parse_countries,
    parse_holdings_date,
)

ISIN = 'IE00BDR55F85'
SHOW_MORE = f'/en/etf-profile.html?9-1.0-holdingsSection-countries-loadMoreCountries&isin={ISIN}&_wicket=1'


def country_rows(rows: list[tuple[str, str]]) -> str:
    return ''.join(
        '<tr data-testid="etf-holdings_countries_row">'
        f'<td data-testid="tl_etf-holdings_countries_value_name">{name}</td>'
        f'<td><div class="right ws"><span data-testid="tl_etf-holdings_countries_value_percentage">{weight}</span>'
        '</div></td></tr>'
        for name, weight in rows
    )


def profile_page(rows: list[tuple[str, str]], show_more: bool = True) -> str:
    script = f'Wicket.Ajax.ajax({{"u":"{SHOW_MORE}","c":"loadMoreCountries225","e":"click","pd":true}});;'
    return (
        '<html><h3 data-testid="hl_etf-holdings_countries_header">Countries</h3>'
        f'<table data-testid="etf-holdings_countries_table"><tbody>{country_rows(rows)}</tbody></table>'
        '<span data-testid="tl_etf-holdings_reference-date">As of 30/11/2026</span>'
        f'<script>{script if show_more else ""}</script></html>'
    )


def show_more_answer(rows: list[tuple[str, str]]) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?><ajax-response><component id="countriesTable23a" ><![CDATA['
        f'<table class="table mb-0"><tbody>{country_rows(rows)}</tbody></table>]]></component></ajax-response>'
    )


class FakeSession:
    """justETF's answers by URL (the profile by ISIN), and the requests sent."""

    def __init__(self, answers: dict[str, str]):
        self.answers, self.sent = answers, []

    def get(self, url, params=None, headers=None, timeout=None):
        full = url if params is None else f'{url}?isin={params["isin"]}'
        self.sent.append((full, headers))
        return SimpleNamespace(text=self.answers[full], url=full, raise_for_status=lambda: None)


TOP = [('United States', '59.04%'), ('Japan', '6.53%'), ('Other', '34.43%')]
FULL = [('United States', '59.04%'), ('Japan', '6.53%'), ('Taiwan', '5.82%'), ('South Korea', '1.03%')]
FULL += [('Other', '27.58%')]


def test_the_countries_of_a_fund_come_from_its_full_list():
    session = FakeSession(
        {
            f'{PROFILE_URL}?isin={ISIN}': profile_page(TOP),
            f'https://www.justetf.com{SHOW_MORE}': show_more_answer(FULL),
        }
    )
    fund = fetch_fund_countries(ISIN, session)
    assert fund.weights == pytest.approx({'United States': 0.5904, 'Japan': 0.0653, 'Taiwan': 0.0582,
                                          'South Korea': 0.0103, 'Other': 0.2758})  # fmt: skip
    assert fund.holdings_date == date(2026, 11, 30)
    show_more_headers = session.sent[1][1]  # the Ajax request of the page's Show more link
    assert show_more_headers['Wicket-Ajax'] == 'true'
    assert show_more_headers['Wicket-Ajax-BaseURL'] == f'en/etf-profile.html?isin={ISIN}'


def test_a_page_without_show_more_gives_its_countries():
    fund = fetch_fund_countries(ISIN, FakeSession({f'{PROFILE_URL}?isin={ISIN}': profile_page(TOP, show_more=False)}))
    assert list(fund.weights) == ['United States', 'Japan', 'Other']


def test_an_isin_justetf_does_not_list_has_no_countries():
    # justETF answers with its search page: no countries, and no second request
    session = FakeSession({f'{PROFILE_URL}?isin=IT0005363111': '<html>search results</html>'})
    assert fetch_fund_countries('IT0005363111', session) is None
    assert len(session.sent) == 1


def test_the_countries_and_the_date_parsed():
    assert parse_countries(country_rows([('C&ocirc;te d&#39;Ivoire', ' 1.50% ')])) == {"Côte d'Ivoire": 0.015}
    assert parse_holdings_date(profile_page(TOP)) == date(2026, 11, 30)
    assert parse_holdings_date('<html></html>') is None


def test_weights_not_adding_up_get_the_rest_as_other():
    assert complete({'United States': 0.6, 'Japan': 0.1}) == pytest.approx({'United States': 0.6, 'Japan': 0.1,
                                                                            'Other': 0.3})  # fmt: skip
    assert complete({'United States': 0.6, 'Other': 0.3}) == pytest.approx({'United States': 0.6, 'Other': 0.4})
    assert complete({'A': 0.6, 'B': 0.4002}) == pytest.approx({'A': 0.6 / 1.0002, 'B': 0.4002 / 1.0002})


NOW = datetime(2026, 12, 31, 10)


def fake_fetch(answers: dict):
    def fetch(isin, name):
        answer = answers[isin]
        if isinstance(answer, Exception):
            raise answer
        return 'justETF', answer

    return fetch


def test_the_countries_saved_and_fetched_again_after_a_month(temp_db):
    world = FundCountries({'United States': 0.7, 'Other': 0.3}, date(2026, 11, 30))
    answers = {'IE1': world, 'IT2': None, 'IE3': requests.ConnectionError('no network')}
    funds = dict.fromkeys(['IE1', 'IT2', 'IE3'])
    results = fund_countries.update_fund_countries(funds, NOW, fetch=fake_fetch(answers), pause=0)
    assert results == {'justETF': 1, 'not found': 1, 'failed': 1}
    saved = sql.query_fund_countries(['IE1', 'IT2', 'IE3'])
    assert saved.values.tolist() == [['IE1', 'United States', 0.7], ['IE1', 'Other', 0.3]]
    fetches = sql.query_fund_countries_fetches(['IE1', 'IT2', 'IE3'])
    assert fetches['found'].to_dict() == {'IE1': True, 'IT2': False}  # a failed request saves nothing
    assert fetches.at['IE1', 'source'] == 'justETF'
    assert fetches.at['IE1', 'holdings_date'] == pd.Timestamp('2026-11-30')
    # the failed one at once, the others a month later
    assert fund_countries.due_funds(['IE1', 'IT2', 'IE3'], NOW + timedelta(days=29)) == ['IE3']
    assert fund_countries.due_funds(['IE1', 'IT2', 'IE3'], NOW + fund_countries.REFRESH_EVERY) == ['IE1', 'IT2', 'IE3']


def test_a_fund_no_longer_found_keeps_its_countries(temp_db):
    sql.save_fund_countries('IE1', {'Japan': 1.0}, date(2026, 11, 30), NOW, 'iShares')
    later = NOW + timedelta(days=31)
    fund_countries.update_fund_countries({'IE1': None}, later, fetch=fake_fetch({'IE1': None}), pause=0)
    assert sql.query_fund_countries(['IE1'])[['country', 'weight']].values.tolist() == [['Japan', 1.0]]
    fetch = sql.query_fund_countries_fetches(['IE1']).loc['IE1']
    assert not fetch['found'] and fetch['holdings_date'] == pd.Timestamp('2026-11-30') and fetch['source'] == 'iShares'


def test_the_background_update_fetches_the_due_funds_and_retries_the_failed_later(temp_db, monkeypatch):
    monkeypatch.setattr(price_updates, 'account_funds', lambda: {'IE1': 'iShares Core MSCI World', 'IE3': None})
    calls = []

    def update(funds, now, before_each=None):
        calls.append(funds)
        if 'IE1' in funds:
            sql.save_fund_countries('IE1', {'Japan': 1.0}, None, now, 'iShares')
        return {'found': 1, 'failed': 1}

    monkeypatch.setattr(price_updates, 'update_fund_countries', update)
    updater = price_updates.BackgroundUpdater()
    assert updater.update_fund_countries(NOW) == {'found': 1, 'failed': 1}
    assert updater.update_fund_countries(NOW + timedelta(minutes=15)) == {}  # IE3 failed: not before RETRY_AFTER
    updater.update_fund_countries(NOW + price_updates.RETRY_AFTER)
    assert calls == [{'IE1': 'iShares Core MSCI World', 'IE3': None}, {'IE3': None}]


@pytest.mark.parametrize(
    'country, region',
    [
        ('United States', 'North America'),
        ('Italy', 'Euro Area'),
        ('Bulgaria', 'Euro Area'),  # in the euro since 2026
        ('United Kingdom', 'UK'),
        ('Switzerland', 'Switzerland'),
        ('Japan', 'Japan'),
        ('Hong Kong', 'Pacific ex Japan'),
        ('Norway', 'Other developed'),
        ('Israel', 'Other developed'),
        ('China', 'Emerging Markets'),
        ('South Korea', 'Emerging Markets'),
        ('Saudi Arabia', 'Emerging Markets'),
        ('Supranational', OTHER_COUNTRIES),
    ],
)
def test_the_region_of_a_country(country, region):
    assert country_region(country) == region


def test_the_country_of_a_bond_or_stock_from_its_isin():
    assert isin_country('IT0005363111') == 'Italy'
    assert isin_country('US0378331005') == 'United States'
    assert isin_country('XS1234567890') is None  # an international ISIN
    assert isin_country(None) is None


HOLDINGS = pd.DataFrame(
    {
        'weight': [0.6, 0.3, 0.1],
        'symbol': ['WORLD', 'BTP', 'NEW'],
        'isin': ['IE1', 'IT0005363111', 'IE9'],
        'product_type': ['ETF', 'BOND', 'ETF'],
    },
    index=[1, 2, 3],
)
WORLD = pd.DataFrame(
    [('IE1', 'United States', 0.5), ('IE1', 'Italy', 0.2), ('IE1', 'Japan', 0.2), ('IE1', 'Other', 0.1)],
    columns=['isin', 'country', 'weight'],
)


def test_each_holding_spread_over_its_countries():
    # a fund over the countries of its holdings (the part justETF does not list Unknown), a bond from its ISIN, a fund
    # without countries yet Unknown
    table = holdings_by_country(HOLDINGS, WORLD)
    assert table[['symbol', 'country', 'region']].values.tolist() == [
        ['WORLD', 'United States', 'North America'],
        ['WORLD', 'Italy', 'Euro Area'],
        ['WORLD', 'Japan', 'Japan'],
        ['WORLD', UNKNOWN, UNKNOWN],
        ['BTP', 'Italy', 'Euro Area'],
        ['NEW', UNKNOWN, UNKNOWN],
    ]
    assert table['weight'].tolist() == pytest.approx([0.3, 0.12, 0.12, 0.06, 0.3, 0.1])
    countries = breakdown(table, 'country')
    assert countries.index.tolist() == ['Italy', 'United States', 'Japan', UNKNOWN]
    assert countries.loc['Italy', 'weight'] == pytest.approx(0.42)
    assert countries.loc['Italy', 'symbols'] == 'WORLD, BTP'
    assert countries.loc[UNKNOWN, 'weight'] == pytest.approx(0.16)
    assert countries.loc[UNKNOWN, 'symbols'] == 'WORLD, NEW'  # the funds it comes from


def test_the_smallest_countries_grouped():
    table = pd.DataFrame(
        {'weight': [0.5, 0.2, 0.1, 0.05, 0.15], 'symbols': ['A'] * 5},
        index=['United States', 'Japan', 'France', 'Brazil', UNKNOWN],
    )
    grouped = group_smallest(table, top=2)
    assert grouped.index.tolist() == ['United States', 'Japan', OTHER_COUNTRIES, UNKNOWN]
    assert grouped['weight'].tolist() == pytest.approx([0.5, 0.2, 0.15, 0.15])
    assert grouped.loc[OTHER_COUNTRIES, 'symbols'] == 'France, Brazil'
    assert group_smallest(table, top=4).equals(table)


def test_the_geography_from_the_stored_countries(temp_db):
    weights = dict(zip(WORLD['country'], WORLD['weight'], strict=True))
    sql.save_fund_countries('IE1', weights, date(2026, 10, 31), NOW, 'iShares')
    geo = geography(HOLDINGS)
    assert geo.countries.index.tolist() == ['Italy', 'USA', 'Japan', UNKNOWN]  # short names
    assert geo.regions.index.tolist() == ['Euro Area', 'North America', 'Japan', UNKNOWN]
    assert geo.regions['weight'].sum() == pytest.approx(1)
    assert geo.holdings_dates == [date(2026, 10, 31)]
    assert geo.sources == ['iShares']


def test_the_footnote_gives_the_sources_and_the_months_of_the_holdings():
    from portfolio_manager.dashboard.portfolio_page import GEOGRAPHY_FOOTNOTE, geography_footnote

    assert geography_footnote([], []) == GEOGRAPHY_FOOTNOTE
    sources = f'{GEOGRAPHY_FOOTNOTE}<br>Fund countries: iShares, justETF<br>Holdings of '
    assert geography_footnote([date(2026, 11, 30)], ['iShares', 'justETF']) == sources + 'Nov 2026'
    assert (
        geography_footnote([date(2026, 7, 30), date(2026, 11, 30)], ['iShares', 'justETF']) == sources + 'Jul–Nov 2026'
    )
    dates = [date(2025, 12, 31), date(2026, 11, 30)]
    assert geography_footnote(dates, ['iShares', 'justETF']) == sources + 'Dec 2025–Nov 2026'


def test_the_sources_listed_with_justetf_last(temp_db):
    for isin, source in [('IE1', 'justETF'), ('IE2', 'Vanguard'), ('IE3', 'iShares')]:
        sql.save_fund_countries(isin, {'Japan': 1.0}, date(2026, 11, 30), NOW, source)
    holdings = pd.DataFrame(
        {'weight': [0.5, 0.3, 0.2], 'symbol': ['A', 'B', 'C'], 'isin': ['IE1', 'IE2', 'IE3'], 'product_type': 'ETF'}
    )
    assert geography(holdings).sources == ['iShares', 'Vanguard', 'justETF']


def test_the_switch_of_the_geography_pie_is_in_its_card_outside_the_spinner():
    from portfolio_manager.dashboard.portfolio_page import geography_card

    loading, switch = geography_card().children.children
    assert loading.children.id == 'fig_geography'
    assert (switch.id, switch.value, switch.label) == ('geography-regions', False, 'Regions')


def test_other_countries_and_unknown_have_their_own_colors():
    from portfolio_manager.dashboard.portfolio_page import (
        OTHER_COUNTRIES_COLOR,
        UNKNOWN_COLOR,
        get_fig_breakdown,
    )

    labels = [f'Country {n}' for n in range(20)] + [OTHER_COUNTRIES, UNKNOWN]
    weights = [0.4, 0.2, 0.1] + [0.01] * 17 + [0.09, 0.04]
    pie = get_fig_breakdown(pd.DataFrame({'weight': weights, 'symbols': 'A'}, index=labels), 'Geography').data[0]
    assert pie.marker.colors[-2:] == (OTHER_COUNTRIES_COLOR, UNKNOWN_COLOR)
    countries = pie.marker.colors[:-2]  # twenty countries, twenty colors, none grey
    assert len(set(countries)) == 20 and not {OTHER_COUNTRIES_COLOR, UNKNOWN_COLOR} & set(countries)


def test_a_long_legend_in_two_columns():
    # twenty countries do not fit one column of the card (it would scroll); the regions do
    from portfolio_manager.dashboard.portfolio_page import (
        PIE_LEGEND,
        PIE_LEGEND_ROWS,
        TWO_COLUMN_PIE_LEGEND,
        get_fig_breakdown,
    )

    def legend(rows: int):
        table = pd.DataFrame({'weight': 1.0, 'symbols': 'A'}, index=[f'Country {n}' for n in range(rows)])
        return get_fig_breakdown(table, 'Geography').layout.legend

    assert legend(PIE_LEGEND_ROWS).orientation == PIE_LEGEND['orientation'] == 'v'
    assert legend(PIE_LEGEND_ROWS + 1).orientation == TWO_COLUMN_PIE_LEGEND['orientation'] == 'h'
    assert legend(PIE_LEGEND_ROWS + 1).entrywidth == TWO_COLUMN_PIE_LEGEND['entrywidth']


def test_the_pies_have_the_same_margins_and_their_labels_inside():
    # no label outside a slice (it would shrink its pie): the pies of a row have the same size
    from types import SimpleNamespace

    from portfolio_manager.dashboard.portfolio_data import AllocationRiskLabels as Labels
    from portfolio_manager.dashboard.portfolio_page import (
        PIE_MARGIN,
        get_fig_allocation,
        get_fig_breakdown,
        get_fig_risk_contrib,
    )

    alloc = pd.DataFrame({Labels.SYMBOL: ['A', 'B'], Labels.NAME: ['a', 'b'], Labels.ALLOCATION: [0.99, 0.01],
                          Labels.RISK_CONTRIB: [0.995, 0.005]})  # fmt: skip
    data = SimpleNamespace(alloc_risk_df=alloc)
    table = pd.DataFrame({'weight': [0.99, 0.01], 'symbols': 'A'}, index=['USA', 'Japan'])
    for fig in (get_fig_allocation(data), get_fig_risk_contrib(data), get_fig_breakdown(table, 'Geography')):
        assert fig.data[0].textposition == 'inside' and fig.layout.uniformtext.mode == 'hide'
        assert (fig.layout.margin.l, fig.layout.margin.r) == (PIE_MARGIN['l'], PIE_MARGIN['r'])


def test_the_footnote_is_left_aligned():
    from portfolio_manager.dashboard.portfolio_page import get_fig_breakdown

    table = pd.DataFrame({'weight': [1.0], 'symbols': 'A'}, index=['USA'])
    note = get_fig_breakdown(table, 'Geography', footnote='line 1<br>line 2').layout.annotations[0]
    assert (note.xanchor, note.align) == ('left', 'left')


def test_the_upgrade_marks_the_countries_saved_before_as_justetf_and_fetches_them_again(temp_db):
    from sqlalchemy import text

    from portfolio_manager.storage.migrations import UPGRADE_STEPS

    with temp_db.begin() as connection:
        connection.execute(text('DROP TABLE fund_countries_fetches'))
        connection.execute(text(
            'CREATE TABLE fund_countries_fetches (isin VARCHAR PRIMARY KEY, fetched_at DATETIME NOT NULL, '
            'found BOOLEAN NOT NULL, holdings_date DATE)'
        ))  # fmt: skip
        connection.execute(text("INSERT INTO fund_countries_fetches VALUES ('IE1', '2026-12-30 10:00:00', 1, NULL)"))
        connection.execute(text("INSERT INTO fund_countries_fetches VALUES ('IE2', '2026-12-30 10:00:00', 0, NULL)"))
        UPGRADE_STEPS[11](connection)
        UPGRADE_STEPS[11](connection)  # once the column is there, nothing more
    fetches = sql.query_fund_countries_fetches(['IE1', 'IE2'])
    assert fetches['source'].to_dict() == {'IE1': 'justETF', 'IE2': None}
    assert fund_countries.due_funds(['IE1', 'IE2'], NOW) == ['IE1', 'IE2']  # fetched again, from the issuers
