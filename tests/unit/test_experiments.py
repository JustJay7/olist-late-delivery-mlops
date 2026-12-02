"""Hyperopt search space, fairness per region and the importance plot of the training flow."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from flows.training_flow import (
    REGIONS,
    STATE_TO_REGION,
    importance_figure,
    make_logistic_regression,
    recall_by_region,
)
from olist_mlops.schema import BRAZILIAN_STATES, INPUT_COLUMNS


def test_every_state_belongs_to_exactly_one_region():
    assert sorted(STATE_TO_REGION) == sorted(BRAZILIAN_STATES)
    assert sum(len(states) for states in REGIONS.values()) == 27


def test_recall_by_region_counts_flagged_late_orders():
    states = pd.Series(["SP", "SP", "RJ", "BA", "BA", "AM"])
    late = pd.Series([1, 1, 0, 1, 1, 0])
    scores = np.array([0.9, 0.1, 0.9, 0.8, 0.7, 0.2])
    table = recall_by_region(states, late, scores, threshold=0.75).set_index("region")
    assert table.loc["Southeast", "recall_top10"] == 0.5  # 1 of the 2 late SP orders flagged
    assert table.loc["Northeast", "recall_top10"] == 0.5  # 0.8 flagged, 0.7 not
    assert np.isnan(table.loc["North", "recall_top10"])  # no late orders, no recall
    assert list(table.index) == ["North", "Northeast", "Southeast"]


def test_sweep_builds_the_674_logistic_regression_with_the_trial_settings():
    model = make_logistic_regression(C=0.5, min_frequency=50)
    assert model.named_steps["clf"].C == 0.5
    assert model.named_steps["clf"].l1_ratio == 1
    assert model.get_params()["pre__categories__onehot__min_frequency"] == 50


def test_importance_figure_has_one_bar_per_input():
    fake = SimpleNamespace(
        importances_mean=np.linspace(0, 0.02, len(INPUT_COLUMNS)),
        importances_std=np.zeros(len(INPUT_COLUMNS)),
    )
    fig = importance_figure(fake)
    assert len(fig.axes[0].patches) == len(INPUT_COLUMNS)
