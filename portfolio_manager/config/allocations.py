"""Strategic asset allocations of an account (saved in the database under a name): the target weight of each asset
class, optionally split within a class by region or by sub-class, the instruments chosen for each part, and how
their weights are set (by hand, or by an optimization within ranges around the class targets).
"""

from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from portfolio_manager.optimization.settings import OptimizationSettings, class_bounds

REBALANCING_FREQ_LABELS = {'M': 'Monthly', 'Q': 'Quarterly', 'Y': 'Yearly'}
WEIGHT_MODES = ('manual', 'optimize')
# how a class may be split: by the region of its funds, or by their sub-class (equity segment, bond type, commodity or
# crypto group); see analytics.subclasses
SPLITS = ('region', 'sub_class')
TOLERANCE = 1e-6  # of the sums of weights
NAME_FORBIDDEN = '/\\:*?"<>|'  # characters a name may not contain (it names the files of its backtest)
BENCHMARK_NAME = 'Benchmark'  # the entry of the SAA page that loads the account's benchmark: no allocation takes it
DEFAULT_TXN_COST_PROP = 0.001  # transaction costs of a backtest: 0.10% of the value of each trade
MAX_TXN_COST_PROP = 0.05
DEFAULT_INITIAL_CAPITAL = 1_000_000.0  # the cash a backtest starts with, in the account currency
# the macro asset classes, in their order (the classes of analytics.classification)
ASSET_CLASSES = [
    'Equity',
    'Fixed Income',
    'Money Market',
    'Commodities',
    'Real Estate',
    'Crypto',
    'Multi-Asset',
    'Alternatives',
]
# starting points for the class weights
PRESETS = {
    'Conservative': {'Equity': 0.3, 'Fixed Income': 0.6, 'Money Market': 0.05, 'Commodities': 0.05},
    'Balanced': {'Equity': 0.6, 'Fixed Income': 0.35, 'Commodities': 0.05},
    'Growth': {'Equity': 0.8, 'Fixed Income': 0.15, 'Commodities': 0.05},
    'All equity': {'Equity': 1.0},
}


def part_key(asset_class: str, value: str) -> str:
    """The name of a sub-class in the constraints of an optimization, e.g. Fixed Income · Corporate."""
    return f'{asset_class} · {value}'


def percent_text(fraction: float) -> str:
    """A weight as a percentage with the decimals it has (up to 2), e.g. 30%, 30.5%, 24.25%."""
    text = f'{100 * fraction:.2f}'.rstrip('0').rstrip('.')
    return f'{"0" if text == "-0" else text}%'


def default_settings() -> OptimizationSettings:
    """Optimization settings of a new allocation: fully invested, no limit per instrument or on the volatility (the
    asset class ranges keep the allocation).
    """
    return OptimizationSettings(min_pf_exposure=1.0, max_pf_exposure=1.0, max_asset_exposure=1.0, max_vol=None)


@dataclass(frozen=True)
class Bucket:
    """A part of an asset class (a region or a sub-class, by the split of the class) and its weight in the class; the
    part of a class that is not split has no value.
    """

    asset_class: str
    value: str | None
    weight: float  # fraction of the class


@dataclass(frozen=True)
class AllocationInstrument:
    """An instrument chosen for a bucket: its Yahoo Finance listing, the ISIN of its fund, and its weight in the bucket
    (manual weights).
    """

    ticker: str
    isin: str | None
    asset_class: str
    bucket: str | None  # value of the bucket (None: the class is not split)
    weight: float  # fraction of the bucket


@dataclass
class Allocation:
    """A strategic asset allocation: class targets, splits, buckets, instruments, weight mode and settings."""

    name: str
    class_targets: dict[str, float] = field(default_factory=dict)  # fraction of the portfolio
    splits: dict[str, str] = field(default_factory=dict)  # class -> region or sub_class (classes not split: absent)
    buckets: list[Bucket] = field(default_factory=list)
    instruments: list[AllocationInstrument] = field(default_factory=list)
    weight_mode: str = 'manual'
    settings: OptimizationSettings = field(default_factory=default_settings)
    rebalancing_freq: str = 'Q'
    # transaction costs of the backtest: a fraction of the value of each trade, plus a fixed amount (account currency)
    # for each instrument traded
    txn_cost_prop: float = DEFAULT_TXN_COST_PROP
    txn_cost_fixed: float = 0.0
    txn_cost_max: float | None = (
        None  # cap of the costs of each instrument traded, in the account currency (None: none)
    )
    initial_capital: float = DEFAULT_INITIAL_CAPITAL  # the cash the backtest starts with, in the account currency

    def active_classes(self) -> list[str]:
        """The classes with a positive target, in their order."""
        return [c for c, w in self.class_targets.items() if w > 0]

    def class_buckets(self, asset_class: str) -> list[Bucket]:
        """The buckets of a class: its parts with a positive weight, or the whole class if it is not split."""
        if asset_class not in self.splits:
            return [Bucket(asset_class, None, 1.0)]
        return [b for b in self.buckets if b.asset_class == asset_class and b.weight > 0]

    def bucket_instruments(self, asset_class: str, bucket: str | None) -> list[AllocationInstrument]:
        """The instruments chosen for a bucket."""
        return [i for i in self.instruments if i.asset_class == asset_class and i.bucket == bucket]

    def active_instruments(self) -> list[AllocationInstrument]:
        """The instruments of the classes with a target and of their parts with a weight: those backtested. The others
        (chosen for a part or a class since set to 0) stay in the allocation, for when their part gets a weight again.
        """
        return [
            instrument
            for asset_class in self.active_classes()
            for bucket in self.class_buckets(asset_class)
            for instrument in self.bucket_instruments(asset_class, bucket.value)
        ]

    def problems(self) -> list[str]:
        """What keeps the allocation from being backtested (empty if nothing does), in the order of the steps."""
        found = []
        if not self.name.strip():
            found.append('The allocation needs a name')
        elif any(c in self.name for c in NAME_FORBIDDEN):
            found.append(f'The name must not contain any of {" ".join(NAME_FORBIDDEN)}')
        elif self.name.strip().casefold() == BENCHMARK_NAME.casefold():
            found.append(f'"{BENCHMARK_NAME}" is the name of the benchmark entry: choose another name')
        if not 0.0 <= self.txn_cost_prop <= MAX_TXN_COST_PROP:
            found.append(f'The proportional transaction costs must be between 0% and {percent_text(MAX_TXN_COST_PROP)}')
        if self.txn_cost_fixed < 0:
            found.append('The fixed transaction costs must not be negative')
        if self.txn_cost_max is not None and self.txn_cost_max <= 0:
            found.append('The transaction fee cap must be positive (or empty: no cap)')
        if self.initial_capital <= 0:
            found.append('The initial capital must be positive')
        if any(w < 0 for w in self.class_targets.values()) or abs(sum(self.class_targets.values()) - 1) > TOLERANCE:
            total = percent_text(sum(self.class_targets.values()))
            found.append(f'The asset class weights add up to {total}, not 100%')
        for asset_class, split in self.splits.items():
            if split not in SPLITS:
                found.append(f'{asset_class}: unknown split {split}')
                continue
            weights = [b.weight for b in self.buckets if b.asset_class == asset_class]
            if self.class_targets.get(asset_class, 0) > 0 and (
                any(w < 0 for w in weights) or abs(sum(weights) - 1) > TOLERANCE
            ):
                found.append(
                    f'{asset_class}: the weights of its sub-classes add up to {percent_text(sum(weights))}, not 100%'
                )
        tickers = [i.ticker for i in self.instruments]
        if len(set(tickers)) < len(tickers):
            found.append('An instrument is chosen twice')
        for asset_class in self.active_classes():
            for bucket in self.class_buckets(asset_class):
                chosen = self.bucket_instruments(asset_class, bucket.value)
                label = asset_class if bucket.value is None else f'{asset_class} - {bucket.value}'
                if not chosen:
                    found.append(f'{label}: no instrument chosen')
                elif self.weight_mode == 'manual' and abs(sum(i.weight for i in chosen) - 1) > TOLERANCE:
                    found.append(f'{label}: the weights of its instruments must add up to 100%')
        if self.weight_mode not in WEIGHT_MODES:
            found.append(f'Unknown weight mode {self.weight_mode}')
        if self.rebalancing_freq not in REBALANCING_FREQ_LABELS:
            found.append(f'Unknown rebalancing frequency {self.rebalancing_freq}')
        problem = self.settings.validate()
        if problem is not None:
            found.append(problem)
        return found

    def validate(self):
        """Raise ValueError (with the first problem) if the allocation cannot be backtested."""
        found = self.problems()
        if found:
            raise ValueError(found[0])

    def to_dict(self) -> dict[str, Any]:
        """The allocation as plain data (JSON), e.g. to keep it in the browser while it is edited."""
        data = asdict(self)
        data['settings'] = dict(self.settings.to_series().items())
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> 'Allocation':
        """An allocation from its plain data (see to_dict)."""
        return cls(
            name=data['name'],
            class_targets=dict(data['class_targets']),
            splits=dict(data['splits']),
            buckets=[Bucket(**b) for b in data['buckets']],
            instruments=[AllocationInstrument(**i) for i in data['instruments']],
            weight_mode=data['weight_mode'],
            settings=OptimizationSettings.from_series(pd.Series(data['settings'])),
            rebalancing_freq=data['rebalancing_freq'],
            txn_cost_prop=data.get('txn_cost_prop', DEFAULT_TXN_COST_PROP),
            txn_cost_fixed=data.get('txn_cost_fixed', 0.0),
            txn_cost_max=data.get('txn_cost_max'),
            initial_capital=data.get('initial_capital', DEFAULT_INITIAL_CAPITAL),
        )

    def target_weights(self) -> dict[str, float]:
        """Weight of each instrument backtested (active_instruments) in the portfolio with manual weights: class
        target x weight of its bucket in the class x its weight in the bucket.
        """
        buckets = {(b.asset_class, b.value): b.weight for c in self.active_classes() for b in self.class_buckets(c)}
        return {
            i.ticker: self.class_targets[i.asset_class] * buckets[(i.asset_class, i.bucket)] * i.weight
            for i in self.active_instruments()
        }

    def asset_classes(self) -> dict[str, tuple[str, ...]]:
        """The groups of each instrument backtested, for the constraints of an optimization: its asset class, and
        its sub-class (part_key) if its class is divided.
        """
        return {
            i.ticker: (i.asset_class,) if i.bucket is None else (i.asset_class, part_key(i.asset_class, i.bucket))
            for i in self.active_instruments()
        }

    def class_bounds(self) -> dict[str, tuple[float, float]]:
        """The (min, max) weight in the portfolio of each class with a target (its target plus or minus the asset
        class tolerance) and of each of their sub-classes with a weight (class target x sub-class weight, plus or minus
        the sub-class tolerance); none for a level whose tolerance is not set (unconstrained).
        """
        bounds = {}
        if self.settings.class_tolerance is not None:
            targets = {c: self.class_targets[c] for c in self.active_classes()}
            bounds.update(class_bounds(targets, self.settings.class_tolerance))
        if self.settings.sub_class_tolerance is not None:
            parts = {
                part_key(c, b.value): self.class_targets[c] * b.weight
                for c in self.active_classes()
                if c in self.splits
                for b in self.class_buckets(c)
            }
            bounds.update(class_bounds(parts, self.settings.sub_class_tolerance))
        return bounds
