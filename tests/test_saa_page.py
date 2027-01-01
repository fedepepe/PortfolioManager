import json

import pandas as pd
import pytest

import portfolio_manager.dashboard.saa_data as data
from portfolio_manager.config.accounts import Account, Brokers
from portfolio_manager.config.allocations import Allocation, AllocationInstrument, Bucket

CHF = Account('Portfolio CHF', Brokers.DEGIRO, 'config.json', 'CHF')


def balanced() -> Allocation:
    return Allocation(
        name='Balanced',
        class_targets={'Equity': 0.6, 'Fixed Income': 0.4},
        splits={'Equity': 'region'},
        buckets=[Bucket('Equity', 'Switzerland', 0.25), Bucket('Equity', 'Global', 0.75)],
        instruments=[
            AllocationInstrument('CHSPI.SW', 'CH0237935652', 'Equity', 'Switzerland', 1.0),
            AllocationInstrument('VWRL.SW', 'IE00B3RBWM25', 'Equity', 'Global', 1.0),
            AllocationInstrument('CHCORP.SW', None, 'Fixed Income', None, 1.0),
        ],
    )


def test_bucket_keys():
    assert data.bucket_key('Equity', 'Switzerland') == 'Equity|Switzerland'
    assert data.parse_bucket_key('Fixed Income|') == ('Fixed Income', None)
    assert data.parse_bucket_key(data.bucket_key('Equity', 'Euro Area')) == ('Equity', 'Euro Area')


def test_class_weights_from_percentages():
    allocation = data.set_class_targets(balanced(), {'Equity': data.fraction(70), 'Fixed Income': 0.3, 'Crypto': 0.0})
    assert allocation.class_targets == pytest.approx({'Equity': 0.7, 'Fixed Income': 0.3})  # no Crypto at 0%
    assert data.fraction(None) == 0.0 and data.fraction('') == 0.0


def test_a_new_split_starts_without_parts_or_instruments():
    allocation = data.set_split(balanced(), 'Equity', 'region')  # unchanged: everything kept
    assert len(allocation.buckets) == 2 and len(allocation.instruments) == 3
    allocation = data.set_split(allocation, 'Equity', 'sub_class')
    assert allocation.splits['Equity'] == 'sub_class' and allocation.buckets == []
    assert [i.ticker for i in allocation.instruments] == ['CHCORP.SW']  # only the bonds are left
    allocation = data.set_split(allocation, 'Equity', None)
    assert 'Equity' not in allocation.splits


def test_parts_at_zero_dropped():
    allocation = data.set_bucket_weights(balanced(), 'Equity', {'Switzerland': 0.4, 'Global': 0.6, 'US': 0.0})
    assert allocation.buckets == [Bucket('Equity', 'Switzerland', 0.4), Bucket('Equity', 'Global', 0.6)]


def test_a_changed_choice_starts_from_equal_weights():
    allocation = balanced()
    allocation.instruments[1] = AllocationInstrument('VWRL.SW', 'IE00B3RBWM25', 'Equity', 'Global', 0.7)
    same = data.set_bucket_selection(allocation, 'Equity', 'Global', [('VWRL.SW', 'IE00B3RBWM25')])
    assert same.bucket_instruments('Equity', 'Global')[0].weight == 0.7  # the same choice keeps its weights
    changed = data.set_bucket_selection(allocation, 'Equity', 'Global', [('VWRL.SW', 'X'), ('SWDA.SW', 'Y')])
    assert [(i.ticker, i.weight) for i in changed.bucket_instruments('Equity', 'Global')] == [
        ('VWRL.SW', 0.5),
        ('SWDA.SW', 0.5),
    ]
    changed = data.set_instrument_weights(changed, {'VWRL.SW': 0.8, 'SWDA.SW': 0.2})
    assert changed.target_weights()['SWDA.SW'] == pytest.approx(0.6 * 0.75 * 0.2)


def test_summary_with_manual_and_optimized_weights():
    allocation = balanced()
    assert data.summary_rows(allocation) == [
        (0, 'Equity', '60%'),
        (1, 'Switzerland', '15%'),
        (2, 'CHSPI.SW', '15%'),
        (1, 'Global', '45%'),
        (2, 'VWRL.SW', '45%'),
        (0, 'Fixed Income', '40%'),
        (1, 'CHCORP.SW', '40%'),
    ]
    allocation.weight_mode = 'optimize'
    rows = data.summary_rows(allocation)
    assert rows[0] == (0, 'Equity', '55%–65%') and rows[2] == (2, 'CHSPI.SW', 'optimized')


def test_candidates_with_the_chosen_ones_first(monkeypatch):
    calls = []

    def fake_candidates(account, asset_class, split, value, account_currency_only, include_leveraged, search, limit):
        calls.append((value, account_currency_only, search))
        if search == 'VWRL.SW':  # looked up by its ticker, outside the filters
            return pd.DataFrame([{'ticker': 'VWRL.SW', 'isin': 'IE00B3RBWM25', 'name': 'Vanguard', 'MAX_DD': 0.3}])
        rows = [('SWDA.SW', 'iShares', 0.2), ('CSPX.SW', 'S&P 500', float('nan'))]
        return pd.DataFrame([{'ticker': t, 'isin': None, 'name': n, 'MAX_DD': d} for t, n, d in rows])

    monkeypatch.setattr(data, 'bucket_candidates', fake_candidates)
    rows = data.candidate_rows(CHF, balanced(), 'Equity', 'Global')
    assert [r['ticker'] for r in rows] == ['VWRL.SW', 'SWDA.SW', 'CSPX.SW']
    assert rows[2]['MAX_DD'] is None  # missing values as None (plain data for the grid)
    assert calls[0] == ('Global', True, None) and calls[1] == ('Global', False, 'VWRL.SW')
    json.dumps(rows)


def test_completed_steps():
    allocation = balanced()
    assert data.completed_steps(allocation) == {'classes': True, 'splits': True, 'instruments': True}
    allocation.instruments.pop()  # the bonds have no instrument
    assert data.completed_steps(allocation) == {'classes': True, 'splits': True, 'instruments': False}
    allocation.buckets.pop()  # the equity sub-classes add up to 25%: the next step is not complete either
    assert data.completed_steps(allocation) == {'classes': True, 'splits': False, 'instruments': False}
    allocation.class_targets['Equity'] = 0.7
    assert not any(data.completed_steps(allocation).values())


def test_summary_with_the_decimals_of_the_weights():
    allocation = balanced()
    allocation.class_targets = {'Equity': 0.61, 'Fixed Income': 0.39}
    rows = data.summary_rows(allocation)
    assert rows[0] == (0, 'Equity', '61%') and rows[1] == (1, 'Switzerland', '15.25%')  # 61% x 25%


def test_total_colors():
    assert data.weights_total_class(1.0) == 'text-success'
    assert data.weights_total_class(1.05) == 'text-danger' and data.weights_total_class(0.9) == 'text-warning'


def test_new_allocation_from_the_balanced_preset():
    allocation = data.new_allocation()
    assert allocation.name == '' and allocation.class_targets == data.PRESETS['Balanced']
    assert allocation.settings.min_pf_exposure == 1.0 and allocation.settings.max_vol is None


def test_comparison_saved_with_the_backtest_and_read_back(tmp_path, monkeypatch):
    import numpy as np

    import portfolio_manager.storage.tables as tables

    monkeypatch.setattr(tables, 'DERIVED_DIR', str(tmp_path))
    days = pd.bdate_range('2023-01-02', periods=300)
    nav = pd.Series(np.linspace(1000, 1200, len(days)), index=days)
    computed = []

    def fake_comparison(account, index):
        computed.append(len(index))
        return pd.DataFrame({'Benchmark': np.linspace(100, 110, len(index))}, index=index)  # starts at 100

    monkeypatch.setattr(data, 'comparison_navs', fake_comparison)
    navs, metrics = data._comparison(CHF, 'Portfolio CHF SAA Test', 1.0, 'benchmark A', nav)
    assert (
        computed == [300]
        and list(navs.columns) == ['Allocation', 'Benchmark']
        and navs.iloc[0].tolist() == [100.0, 100.0]
    )
    again_navs, again_metrics = data._comparison(CHF, 'Portfolio CHF SAA Test', 1.0, 'benchmark A', nav)  # read back
    assert computed == [300]
    pd.testing.assert_frame_equal(again_navs, navs, check_freq=False)
    for label in metrics:
        pd.testing.assert_series_equal(again_metrics[label], metrics[label], check_dtype=False)
    data._comparison(CHF, 'Portfolio CHF SAA Test', 2.0, 'benchmark A', nav)  # a new run of the backtest: again
    assert computed == [300, 300]
    data._comparison(CHF, 'Portfolio CHF SAA Test', 2.0, 'benchmark B', nav)  # another benchmark: again
    assert computed == [300, 300, 300]


def test_allocation_benchmark_and_portfolio_compared_from_a_common_start(tmp_path, monkeypatch):
    import numpy as np

    import portfolio_manager.storage.tables as tables

    monkeypatch.setattr(tables, 'DERIVED_DIR', str(tmp_path))
    days = pd.bdate_range('2022-01-03', periods=400)
    nav = pd.Series(np.linspace(1000, 1400, len(days)), index=days)
    portfolio_start = days[150]  # the account started trading later than the backtest

    def fake_comparison(account, index):
        portfolio = pd.Series(np.linspace(100, 130, len(index)), index=index).where(index >= portfolio_start)
        return pd.DataFrame({'Benchmark': np.linspace(100, 120, len(index)), 'Portfolio': portfolio}, index=index)

    monkeypatch.setattr(data, 'comparison_navs', fake_comparison)
    navs, metrics = data._comparison(CHF, 'Portfolio EUR SAA Test', 1.0, 'benchmark A', nav)
    assert navs.index[0] == portfolio_start and navs.iloc[0].tolist() == [100.0, 100.0, 100.0]
    assert navs.notna().all().all()
    # the metrics of the three over the same dates
    assert metrics['Allocation']['Total Return'] == pytest.approx(nav.iloc[-1] / nav.loc[portfolio_start] - 1)


def test_series_starting_too_late_left_out_of_the_comparison():
    days = pd.bdate_range('2024-01-01', periods=200)
    navs = pd.DataFrame({'Allocation': 1.0, 'Benchmark': 2.0, 'Portfolio': 3.0}, index=days)
    navs.loc[: days[-30], 'Portfolio'] = None  # only the last 30 days: fewer than the metrics need
    common = data.common_period(navs)
    assert list(common.columns) == ['Allocation', 'Benchmark'] and common.index[0] == days[0]
    assert (common == 100.0).all().all()


def test_only_a_complete_allocation_with_manual_weights_can_be_the_benchmark():
    allocation = balanced()  # 60% equity: Switzerland 25%, Global 75%; 40% bonds; rebalanced quarterly
    assert data.can_be_benchmark(allocation)
    benchmark = data.benchmark_from_allocation(allocation)
    assert [(c.label, c.search, c.ticker, round(c.weight, 6)) for c in benchmark.components] == [
        ('CHSPI.SW', 'CHSPI.SW', 'CHSPI.SW', 0.15),
        ('VWRL.SW', 'VWRL.SW', 'VWRL.SW', 0.45),
        ('CHCORP.SW', 'CHCORP.SW', 'CHCORP.SW', 0.4),
    ]
    assert benchmark.rebalancing_freq == allocation.rebalancing_freq
    benchmark.validate()  # weights adding up to 100%, labels unique
    optimized = balanced()
    optimized.weight_mode = 'optimize'
    incomplete = balanced()
    incomplete.instruments.pop()  # the bonds without an instrument
    assert not data.can_be_benchmark(optimized) and not data.can_be_benchmark(incomplete)


def test_one_lock_per_key():
    from portfolio_manager.utils.locks import key_lock

    assert key_lock(('a', 1)) is key_lock(('a', 1)) and key_lock(('a', 1)) is not key_lock(('a', 2))


def test_start_explained_by_the_instruments_with_the_shortest_history(monkeypatch):
    days = pd.bdate_range('2021-05-20', periods=100)
    weights = pd.DataFrame(0.25, index=days, columns=['CHSPI.SW', 'V3GX.SW', 'IGLC.SW', 'Cash'])
    navs = pd.DataFrame({'Allocation': 100.0}, index=days)
    backtest = data.SavedBacktest(navs=navs, weights=weights, metrics={}, saved_at=None)
    firsts = {'CHSPI.SW': '2016-10-10', 'V3GX.SW': '2021-05-20', 'IGLC.SW': '2020-11-10'}
    asked = []

    def fake_firsts(tickers):
        asked.append(tickers)
        return pd.Series({t: pd.Timestamp(firsts[t]) for t in tickers})

    monkeypatch.setattr(data, 'query_first_close_dates', fake_firsts)
    assert data.start_text(backtest) == 'It starts on 2021-05-20 because V3GX.SW has prices only from 2021-05-20.'
    assert asked[-1] == ['CHSPI.SW', 'V3GX.SW', 'IGLC.SW']  # not the cash
    firsts['IGLC.SW'] = '2021-05-20'  # two instruments start on the same day
    later_days = days + pd.Timedelta(days=92)  # the backtest starts 3 months after the prices
    later = data.SavedBacktest(
        navs=navs.set_axis(later_days), weights=weights.set_axis(later_days), metrics={}, saved_at=None
    )
    assert data.start_text(later) == (
        'It starts on 2021-08-20 because IGLC.SW and V3GX.SW have prices only from 2021-05-20, '
        'and the optimizer needs 3 months of history to compute the initial weights.'
    )


def test_deleting_an_allocation_removes_only_its_saved_backtest(tmp_path, monkeypatch):
    import os

    import portfolio_manager.storage.tables as tables

    monkeypatch.setattr(tables, 'DERIVED_DIR', str(tmp_path / 'derived'))
    monkeypatch.setattr(data, 'DATA_DIR', str(tmp_path / 'data'))
    os.makedirs(tmp_path / 'data')
    paths = {name: data.saved_backtest_paths(CHF, name) for name in ['Growth', 'Growth 2']}
    for folder_tables, folder_comparison, excel in paths.values():
        for folder in (folder_tables, folder_comparison):
            os.makedirs(folder)
            open(os.path.join(folder, 'tables.json'), 'w').close()
        open(excel, 'w').close()
    portfolio = os.path.join(tmp_path / 'derived', 'backtests', 'Portfolio_CHF')  # the account's own backtest
    os.makedirs(portfolio)
    assert data.delete_saved_backtest(CHF, 'Growth') == paths['Growth']
    assert not any(os.path.exists(p) for p in paths['Growth'])
    assert all(os.path.exists(p) for p in paths['Growth 2']) and os.path.isdir(portfolio)  # the others are kept
    assert data.delete_saved_backtest(CHF, 'Growth') == [] and data.delete_saved_backtest(CHF, ' ') == []


def test_set_as_benchmark_saves_it_and_computes_its_backtest(temp_db, monkeypatch):
    import portfolio_manager.dashboard.saa_page as page
    import portfolio_manager.storage.queries as sql

    refreshed = []
    monkeypatch.setattr(page, 'get_account', lambda name: CHF)
    monkeypatch.setattr(page, 'refresh_benchmark', lambda account: refreshed.append(account.name))
    status, version = page.set_benchmark(1, balanced().to_dict(), 'Portfolio CHF')
    saved = sql.query_benchmark('Portfolio CHF')
    assert [(c.label, round(c.weight, 6)) for c in saved.components] == [
        ('CHSPI.SW', 0.15),
        ('VWRL.SW', 0.45),
        ('CHCORP.SW', 0.4),
    ]
    assert saved.rebalancing_freq == 'Q' and refreshed == ['Portfolio CHF'] and status.startswith('Benchmark set')
    assert page.enable_benchmark(balanced().to_dict()) is False  # enabled
    optimized = balanced()
    optimized.weight_mode = 'optimize'
    assert page.enable_benchmark(optimized.to_dict()) is True  # disabled


def test_metrics_table_of_the_page():
    from dash import html

    from portfolio_manager.analytics.metrics import compute_portfolio_metrics
    from portfolio_manager.dashboard.common import header_label, metrics_table

    days = pd.bdate_range('2023-01-02', periods=300)
    nav = pd.Series(range(100, 400), index=days, dtype=float)
    risk = compute_portfolio_metrics(nav=nav, print_results=False, compute_hist_metrics=False)['risk_metrics']
    table = metrics_table({'Growth': risk, 'Portfolio<br>from 2023-06': None})
    header, body = table.children
    titles = header.children.children
    assert [t.children for t in titles[:2]] == ['Performance Metric', ['Growth']]
    assert titles[2].children[0] == 'Portfolio' and isinstance(titles[2].children[1], html.Br)  # two lines
    rows = body.children
    assert len(rows) > 5 and all(len(r.children) == 3 for r in rows)  # metric, Growth, Portfolio (empty)
    # each series underlined in the colour of its line in the chart, in the same order
    assert titles[1].style['borderBottom'].endswith('#636efa') and titles[2].style['borderBottom'].endswith('#EF553B')
    assert header_label('A') == ['A']


def test_backtest_series_shown_allocation_portfolio_benchmark():
    from portfolio_manager.dashboard.saa_page import shown_order

    assert shown_order(['Allocation', 'Benchmark', 'Portfolio']) == ['Allocation', 'Portfolio', 'Benchmark']
    assert shown_order(['Allocation', 'Benchmark']) == ['Allocation', 'Benchmark']  # no saved portfolio backtest


def test_the_benchmark_loaded_as_a_copy_of_the_allocation_it_was_set_from(temp_db):
    import portfolio_manager.storage.queries as sql

    sql.save_allocation(CHF.name, balanced())
    sql.save_benchmark(CHF.name, data.benchmark_from_allocation(balanced()))
    loaded = data.allocation_from_benchmark(CHF)
    assert loaded.name == 'Benchmark variation'  # a new name: saving it keeps the allocation it came from
    assert (loaded.splits, loaded.buckets, loaded.instruments) == (
        balanced().splits,
        balanced().buckets,
        balanced().instruments,
    )
    assert data.benchmark_from_allocation(loaded) == sql.query_benchmark(CHF.name)  # backtested, it is the benchmark
    loaded.name = 'benchmark variation'
    sql.save_allocation(CHF.name, loaded)
    assert data.allocation_from_benchmark(CHF).name == 'Benchmark variation 2'  # the name taken


def test_a_benchmark_not_set_from_an_allocation_loaded_by_asset_class(temp_db, monkeypatch):
    import portfolio_manager.storage.queries as sql
    from portfolio_manager.config.account_settings import Benchmark, BenchmarkComponent

    components = [
        BenchmarkComponent('IWDC', 'IE00B8BVCK12', 0.6, 'IWDC.SW'),
        BenchmarkComponent('HYLD', 'HYLD.L', 0.2, 'HYLD.L'),
        BenchmarkComponent('STHC', 'STHC.SW', 0.2, 'STHC.SW'),
    ]
    sql.save_benchmark(CHF.name, Benchmark(components, rebalancing_freq='M'))
    # the ISIN searched (IWDC) or of the products mapped to the listing (STHC), its class in the catalog; HYLD only by
    # the name of its listing
    monkeypatch.setattr(data, 'query_listing_isins', lambda tickers: {'STHC.SW': 'IE00BWC52G65'})
    catalog = pd.DataFrame({'asset_class': ['Equity', 'Fixed Income']}, index=['IE00B8BVCK12', 'IE00BWC52G65'])
    monkeypatch.setattr(data, 'query_etf_classes', lambda isins: catalog.loc[[i for i in isins if i in catalog.index]])
    names = pd.DataFrame(
        {'name_short': ['ISHARES GLBL HY CP'], 'name_long': ['iShares Global High Yield Corp Bond UCITS ETF']},
        index=['HYLD.L'],
    )
    monkeypatch.setattr(data, 'query_yahoo_instruments', lambda tickers: names)
    loaded = data.allocation_from_benchmark(CHF)
    assert loaded.class_targets == {'Equity': 0.6, 'Fixed Income': pytest.approx(0.4)} and loaded.splits == {}
    assert [(i.ticker, i.isin, i.asset_class, i.bucket, round(i.weight, 6)) for i in loaded.instruments] == [
        ('IWDC.SW', 'IE00B8BVCK12', 'Equity', None, 1.0),
        ('HYLD.L', None, 'Fixed Income', None, 0.5),
        ('STHC.SW', 'IE00BWC52G65', 'Fixed Income', None, 0.5),
    ]
    assert loaded.rebalancing_freq == 'M' and loaded.weight_mode == 'manual' and loaded.problems() == []
    weights = {c.ticker: round(c.weight, 6) for c in data.benchmark_from_allocation(loaded).components}
    assert weights == {'IWDC.SW': 0.6, 'HYLD.L': 0.2, 'STHC.SW': 0.2}
    # an instrument of unknown class: not loaded, the reason given
    monkeypatch.setattr(data, 'query_yahoo_instruments', lambda tickers: names.iloc[:0])
    with pytest.raises(ValueError, match='asset class of HYLD'):
        data.allocation_from_benchmark(CHF)


def test_benchmark_is_a_name_no_allocation_takes():
    allocation = balanced()
    allocation.name = ' benchmark '
    assert any('benchmark entry' in p for p in allocation.problems())


def test_the_benchmark_entry_of_the_allocations_list(temp_db, monkeypatch):
    from types import SimpleNamespace

    from dash import no_update

    import portfolio_manager.dashboard.saa_page as page
    import portfolio_manager.storage.queries as sql

    monkeypatch.setattr(page, 'get_account', lambda name: CHF)
    monkeypatch.setattr(page, 'warm_up', lambda account, allocation: None)
    monkeypatch.setattr(page, 'ctx', SimpleNamespace(triggered_id='saa-select'))
    sql.save_allocation(CHF.name, balanced())
    sql.save_benchmark(CHF.name, data.benchmark_from_allocation(balanced()))
    options = page._options(sql.list_allocations(CHF.name))
    assert [o['label'] for o in options] == ['Benchmark', 'Balanced', '+ New allocation']
    out = page.load_allocation(CHF.name, page.BENCHMARK, balanced().to_dict())
    loaded, backtested, value, name, status = out[0], out[2], out[4], out[5], out[-1]
    assert loaded['name'] == name == 'Benchmark variation' and value == page.BENCHMARK and backtested is None
    assert 'Benchmark loaded' in status
    assert page.enable_delete(page.BENCHMARK) and page.enable_delete(page.NEW) and not page.enable_delete('Balanced')
    # without a listing for an instrument of the benchmark: the allocation shown stays, the reason shown
    from portfolio_manager.config.account_settings import Benchmark, BenchmarkComponent

    sql.save_benchmark(CHF.name, Benchmark([BenchmarkComponent('X', 'IE00B8BVCK12', 1.0)]))
    out = page.load_allocation(CHF.name, page.BENCHMARK, balanced().to_dict())
    assert out[4] == 'Balanced' and out[0] is no_update and 'Benchmark not loaded' in out[-1].children


def test_weights_of_steps_1_and_2_marked_as_overridden_by_an_optimization(monkeypatch):
    from types import SimpleNamespace

    import portfolio_manager.dashboard.saa_page as page

    notes = [{'id': {'type': 'saa-overridden', 'index': i}} for i in ('Equity', 'Crypto', 'Equity|Global')]
    inputs = [
        None,
        [{'id': {'index': 'Equity'}, 'value': 60}, {'id': {'index': 'Crypto'}, 'value': None}],
        [{'id': {'index': 'Equity|Global'}, 'value': 100}],
    ]
    monkeypatch.setattr(page, 'ctx', SimpleNamespace(outputs_list=notes, inputs_list=inputs))
    assert page.show_overridden('optimize', [60, None], [100]) == [page.OVERRIDDEN, '', page.OVERRIDDEN]
    assert page.show_overridden('manual', [60, None], [100]) == ['', '', '']
    allocation = balanced()
    allocation.weight_mode = 'optimize'
    allocation.settings.class_tolerance, allocation.settings.sub_class_tolerance = None, 0.02
    assert page.tolerances_text(allocation) == 'classes free, sub-classes ±2%'
    rows = dict((label, weight) for _, label, weight in data.summary_rows(allocation))
    assert rows['Equity'] == 'optimized' and rows['Switzerland'] == '13%–17%'  # 15% of the portfolio ± 2


def test_the_initial_capital_shown_and_read_with_thousands_separators():
    from portfolio_manager.dashboard.saa_page import capital_text, parse_capital

    assert capital_text(1e6) == '1.000.000'
    assert capital_text(25_000.0) == '25.000'
    for typed in ('1.000.000', "1'000'000", '1,000,000', '1000000', ' 1 000 000 '):
        assert parse_capital(typed) == 1e6
    assert parse_capital('') == 1e6  # empty: the default
    assert parse_capital('abc') is None
    assert parse_capital('0') is None


def test_each_constraint_has_a_button_emptying_it():
    from portfolio_manager.dashboard.saa_page import CLEARABLE_INPUTS, backtest_section

    ids = set()

    def walk(component):
        if isinstance(component, (list, tuple)):
            for child in component:
                walk(child)
        elif hasattr(component, 'to_plotly_json'):
            if isinstance(getattr(component, 'id', None), str):
                ids.add(component.id)
            walk(getattr(component, 'children', None))

    walk(backtest_section())
    assert {f'{c}-clear' for c in CLEARABLE_INPUTS} <= ids
    assert set(CLEARABLE_INPUTS) <= ids
