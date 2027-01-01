from types import SimpleNamespace

import pandas as pd
import pytest
from dash import no_update

from portfolio_manager.dashboard.common import (
    available_windows,
    get_fig_cum_returns,
    in_window,
    window_choice,
    window_returns,
    window_start,
    with_ui_revision,
    with_window_return,
)
from portfolio_manager.dashboard.portfolio_page import get_fig_cum_time_weighted_returns
from portfolio_manager.dashboard.saa_data import ALLOCATION_LABEL, SavedBacktest
from portfolio_manager.dashboard.saa_page import get_fig_saa_navs, get_fig_saa_weights

HISTORY = pd.bdate_range('2020-12-29', '2026-12-09')


def test_windows_covered_by_the_history():
    assert available_windows(HISTORY) == ['1M', '3M', '6M', '1Y', '3Y', '5Y', 'YtD', 'All']
    # three months of this year: neither 3M (it starts on 9 Sep) nor YtD (the same as All)
    assert available_windows(pd.bdate_range('2026-09-15', '2026-12-09')) == ['1M', 'All']
    assert available_windows(pd.DatetimeIndex([])) == []


def test_window_start():
    end = pd.Timestamp('2026-12-09')
    assert window_start('1Y', end) == pd.Timestamp('2025-12-09')
    assert window_start('YtD', end) == pd.Timestamp('2025-12-31')
    assert window_start('All', end) is None


def test_a_window_the_history_does_not_cover_falls_back_to_all():
    short = pd.bdate_range('2024-06-03', '2026-12-09')
    shown, options, value = window_choice('5Y', short)
    assert (shown, value) == ('All', 'All')
    assert [o['value'] for o in options] == ['1M', '3M', '6M', '1Y', 'YtD', 'All']
    # a covered window is kept, and the buttons are left alone (the browser keeps remembering the choice)
    shown, _, value = window_choice('1Y', short)
    assert shown == '1Y' and value is no_update


def test_returns_from_the_close_before_the_window():
    levels = pd.Series(range(100, 100 + len(HISTORY)), index=HISTORY, dtype=float)
    returns = window_returns(levels, '1Y', HISTORY[-1])
    # 9 Dec 2025 is a Tuesday: the base day itself
    assert returns.index[0] == pd.Timestamp('2025-12-09') and returns.iloc[0] == 0.0
    assert returns.iloc[-1] == pytest.approx(levels.iloc[-1] / levels['2025-12-09'] - 1)
    # YtD from the close of the last trading day of the previous year (31 Dec 2025, a Wednesday)
    without_new_year_eve = levels.drop(pd.Timestamp('2025-12-31'))
    ytd = window_returns(without_new_year_eve, 'YtD', HISTORY[-1])
    assert ytd.index[0] == pd.Timestamp('2025-12-30')
    # All: from the first day
    assert window_returns(levels, 'All', HISTORY[-1]).index[0] == HISTORY[0]


def test_a_series_starting_inside_the_window_starts_at_zero_on_its_first_day():
    later = pd.Series(1.0, index=HISTORY[HISTORY >= '2026-06-01'])
    assert window_returns(later * 1.1, '1Y', HISTORY[-1]).index[0] == pd.Timestamp('2026-06-01')
    frame = pd.DataFrame({'a': 1.0}, index=HISTORY)
    assert in_window(frame, '3M', HISTORY[-1]).index[0] == pd.Timestamp('2026-09-09')


def test_legend_with_the_return_over_the_window():
    assert with_window_return('Portfolio', pd.Series([0.0, 0.0642])) == 'Portfolio +6.4%'
    assert with_window_return('Benchmark', pd.Series([0.0, -0.051])) == 'Benchmark -5.1%'
    assert with_window_return('Empty', pd.Series(dtype=float)) == 'Empty'


def test_shared_cumulative_return_chart_ends_with_the_first_series():
    later = pd.Series(1.0, index=HISTORY)
    longer = pd.Series(2.0, index=pd.bdate_range(HISTORY[0], '2026-12-31'))  # e.g. a benchmark one day ahead
    fig = get_fig_cum_returns({'Main': later, 'Other': longer}, '1M')
    assert [trace.x[-1] for trace in fig.data] == [HISTORY[-1], HISTORY[-1]]
    assert fig.layout.yaxis.tickformat == '.0%' and [t.name for t in fig.data] == ['Main +0.0%', 'Other +0.0%']
    assert with_ui_revision(fig, 'Portfolio CHF', '1M').layout.uirevision == 'Portfolio CHF 1M'


def growing(index: pd.DatetimeIndex, daily: float) -> pd.Series:
    return pd.Series([(1 + daily) ** n - 1 for n in range(len(index))], index=index)  # cumulative returns


def test_portfolio_chart_over_one_year_starts_at_zero():
    portfolio = SimpleNamespace(hist_data=SimpleNamespace(cum_time_weighted_return=growing(HISTORY, 0.0003)))
    benchmark = SimpleNamespace(cum_time_weighted_return=growing(HISTORY, 0.0002))
    fig = get_fig_cum_time_weighted_returns(portfolio, benchmark, '1Y')
    for trace in fig.data:
        assert trace.x[0] == pd.Timestamp('2025-12-09') and trace.y[0] == 0.0
    days = len(HISTORY[HISTORY > '2025-12-09'])
    assert fig.data[0].name == f'Portfolio {1.0003**days - 1:+.1%}'
    assert fig.data[1].name.startswith('Benchmark +')


def test_saa_charts_over_a_window():
    navs = pd.DataFrame({ALLOCATION_LABEL: 100 * (1 + growing(HISTORY, 0.0003)), 'Benchmark': 100.0}, index=HISTORY)
    weights = pd.DataFrame({'A': 0.6, 'B': 0.4}, index=HISTORY)
    weights.loc[:'2023-12-31', 'B'] = 0.0  # held in the window or not, its colour stays
    backtest = SavedBacktest(navs=navs, weights=weights, metrics={}, saved_at=None)
    fig = get_fig_saa_navs(backtest, 'Strategy 1', '3Y')
    assert fig.data[0].name.startswith('Strategy 1 +') and fig.data[0].y[0] == 0.0
    assert fig.data[1].name == 'Benchmark +0.0%'
    fig_weights = get_fig_saa_weights(backtest, '1Y')
    assert [t.name for t in fig_weights.data] == ['A', 'B']
    # month ends, the current month's labelled at its end: twelve months from the end of December 2025
    assert fig_weights.data[0].x[0] == pd.Timestamp('2025-12-31') and len(fig_weights.data[0].x) == 13
    # an instrument of the allocation never held (left out by its optimization) shown at 0%, not one no longer in it
    backtest.weights['C'] = 0.0
    backtest.weights['OLD'] = 0.0
    assert [t.name for t in get_fig_saa_weights(backtest, '1Y').data] == ['A', 'B']
    fig_weights = get_fig_saa_weights(backtest, '1Y', ['A', 'B', 'C'])
    assert [t.name for t in fig_weights.data] == ['A', 'B', 'C'] and set(fig_weights.data[2].y) == {0.0}


def test_the_legend_is_inside_the_plot_in_its_emptiest_corner():
    # the instrument chart's (legend_inside); the cumulative returns have theirs across under the plot
    import numpy as np
    import plotly.graph_objects as go

    from portfolio_manager.dashboard.common import (
        RETURNS_LEGEND,
        get_fig_cum_returns,
        legend_corner,
        legend_inside,
    )

    days = pd.bdate_range('2025-01-01', periods=300)
    rising = pd.Series(np.linspace(1.0, 1.5, 300), index=days)
    fig = legend_inside(go.Figure([go.Scatter(x=days, y=rising.values), go.Scatter(x=days, y=rising.values * 1.01)]))
    legend = fig.layout.legend
    assert (legend.orientation, legend.xanchor, legend.yanchor) == ('v', 'left', 'top') and legend.x < 0.1
    returns = get_fig_cum_returns({'Portfolio': rising, 'Benchmark': rising * 1.01}).layout.legend
    assert (returns.orientation, returns.xanchor, returns.yanchor) == ('h', 'center', 'bottom')
    assert returns.yref == RETURNS_LEGEND['yref'] == 'container'
    assert legend_corner(get_fig_cum_returns({'A': rising[::-1].set_axis(days)})) == ('right', 'top')  # falling
    valley = pd.Series(np.r_[np.linspace(1.5, 1.0, 150), np.linspace(1.0, 1.5, 150)], index=days)
    assert legend_corner(get_fig_cum_returns({'A': valley}))[1] == 'bottom'  # a V leaves a lower corner
    peak = pd.Series(np.r_[np.linspace(1.0, 1.5, 150), np.linspace(1.5, 1.0, 150)], index=days)
    assert legend_corner(get_fig_cum_returns({'A': peak})) == ('left', 'top')  # a peak in the middle: the top left
    # no lines yet: the first corner
    assert legend_corner(go.Figure()) == ('left', 'top') and legend_inside(go.Figure()).layout.legend.xanchor == 'left'
