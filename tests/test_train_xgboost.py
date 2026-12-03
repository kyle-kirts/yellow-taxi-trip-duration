import random
from types import SimpleNamespace

import pytest

from yellow_taxi.dataset import LABEL, N_FOLDS
from yellow_taxi.jobs.train_xgboost import parse_args, run
from yellow_taxi.modeling.importance import grouped_importance
from yellow_taxi.modeling.vectors import FEATURES, model_feature_inputs, model_feature_names
from yellow_taxi.modeling.xgb import xgboost_weights

SMALL_GRIDS = [
    "--sample", "1", "--weather", "off",
    "--xgb-trees", "5", "10", "--xgb-depths", "2", "--xgb-learning-rates", "0.1",
    "--xgb-workers", "1",
]


def trips(rng, n, **partition):
    rows = []
    for _ in range(n):
        distance = rng.uniform(0.5, 10.0)
        features = dict.fromkeys(FEATURES, 0.0)
        features["zone_distance_mi"] = distance
        rows.append({**features, **partition, LABEL: 4.0 + 3.0 * distance + rng.gauss(0, 0.5),
                     "PULocationID": rng.randint(1, 5), "DOLocationID": rng.randint(1, 5),
                     "pickup_dow": rng.randint(1, 7), "pickup_month": rng.randint(1, 12)})
    return rows


@pytest.fixture(scope="module")
def prepared_roots(spark, tmp_path_factory):
    rng = random.Random(7)
    root = tmp_path_factory.mktemp("models")
    train = [row for fold in range(N_FOLDS) for row in trips(rng, 40, fold=fold)]
    test = trips(rng, 30, year=2026)
    train_uri, test_uri = (root / "train").as_uri(), (root / "test").as_uri()
    spark.createDataFrame(train).write.partitionBy("fold").parquet(train_uri)
    spark.createDataFrame(test).write.partitionBy("year").parquet(test_uri)
    return train_uri, test_uri


def test_xgboost_is_tuned_on_every_fold(spark, prepared_roots):
    train_uri, test_uri = prepared_roots
    report = run(spark, parse_args(["--cleaned", train_uri, "--test-path", test_uri, "--cv-only", *SMALL_GRIDS]))
    xgb_trials = [trial for trial in report["cv_trials"] if trial["model"] == "xgboost"]
    assert [trial["params"]["n_estimators"] for trial in xgb_trials] == [5, 10]
    assert all(len(trial["fold_metrics"]) == N_FOLDS for trial in xgb_trials)
    assert {trial["model"] for trial in report["cv_trials"]} == {"xgboost"}
    best = min(xgb_trials, key=lambda trial: trial["mean_RMSE_minutes"])
    assert report["selected_params"] == {"xgboost": best["params"]}
    assert report["lowest_cv_rmse"]["params"] == best["params"]
    assert "lowest_cv_mae" not in report
    assert "evaluation" not in report


def test_xgboost_is_scored_on_the_test_set(spark, prepared_roots):
    train_uri, test_uri = prepared_roots
    report = run(spark, parse_args(["--cleaned", train_uri, "--test-path", test_uri, *SMALL_GRIDS]))
    assert list(report["evaluation"]["models"]) == ["xgboost"]
    assert list(report["evaluation"]["fit_seconds"]) == ["xgboost"]
    assert report["evaluation"]["evaluation_rows"] == 30
    importance = report["evaluation"]["models"]["xgboost"]["importance_by_input"]
    assert sum(importance.values()) == pytest.approx(1.0)
    assert max(importance, key=importance.get) == "zone_distance_mi"


def test_xgboost_gain_maps_vector_slots_to_inputs():
    names = model_feature_names(weather=False)
    zone_slot = names.index("PULocationID=3")
    booster = SimpleNamespace(get_score=lambda importance_type: {"f0": 3.0, f"f{zone_slot}": 1.0})
    model = SimpleNamespace(get_booster=lambda: booster)
    weights = xgboost_weights(model, weather=False)
    assert len(weights) == len(names)
    grouped = grouped_importance(weights, weather=False)
    assert list(grouped) == list(dict.fromkeys(["zone_distance_mi", "PULocationID", *model_feature_inputs(False)]))
    assert grouped["zone_distance_mi"] == pytest.approx(0.75)
    assert grouped["PULocationID"] == pytest.approx(0.25)
