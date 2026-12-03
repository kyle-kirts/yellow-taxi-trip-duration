import random

import pytest
from xgboost.spark import SparkXGBRegressorModel

from yellow_taxi.dataset import N_FOLDS
from yellow_taxi.jobs.baseline_models import read_model_trips
from yellow_taxi.jobs import train_final_xgboost
from yellow_taxi.jobs.train_final_xgboost import FINAL_PARAMS, parse_args, run
from yellow_taxi.jobs.train_linear import evaluate
from yellow_taxi.jobs.train_models import prepare_vectors
from yellow_taxi.linear_regression import model_feature_inputs
from test_train_xgboost import trips

SMALL_PARAMS = {"n_estimators": 5, "max_depth": 2, "learning_rate": 0.05}


@pytest.fixture(scope="module")
def prepared_roots(spark, tmp_path_factory):
    rng = random.Random(11)
    root = tmp_path_factory.mktemp("final")
    train = [row for fold in range(N_FOLDS) for row in trips(rng, 40, fold=fold)]
    test = trips(rng, 20, year=2023) + trips(rng, 30, year=2026)
    train_uri, test_uri = (root / "train").as_uri(), (root / "test").as_uri()
    spark.createDataFrame(train).write.partitionBy("fold").parquet(train_uri)
    spark.createDataFrame(test).write.partitionBy("year").parquet(test_uri)
    return train_uri, test_uri


def test_final_params_are_the_tuned_ones():
    assert FINAL_PARAMS == {"n_estimators": 1000, "max_depth": 10, "learning_rate": 0.05}
    args = parse_args([])
    assert args.sample == 1.0
    assert args.weather == "off"


def test_final_model_is_saved_and_scored_by_year(spark, prepared_roots, tmp_path, monkeypatch):
    train_uri, test_uri = prepared_roots
    model_uri = (tmp_path / "model").as_uri()
    monkeypatch.setattr(train_final_xgboost, "MODEL_PATH", model_uri)
    monkeypatch.setattr(train_final_xgboost, "FINAL_PARAMS", SMALL_PARAMS)
    args = parse_args(["--cleaned", train_uri, "--test-path", test_uri, "--xgb-workers", "1"])
    report = run(spark, args)

    assert report["params"] == SMALL_PARAMS
    assert report["train_rows"] == 4 * 40
    assert report["feature_columns"] == model_feature_inputs(False)
    evaluation = report["evaluation"]
    assert evaluation["evaluation_rows"] == 50
    assert {year: score["rows"] for year, score in evaluation["by_year"].items()} == {"2023": 20, "2026": 30}
    assert sum(evaluation["importance_by_input"].values()) == pytest.approx(1.0)

    loaded = SparkXGBRegressorModel.load(model_uri)
    test = prepare_vectors(read_model_trips(spark, args, "test"), args, training=False)
    rows, metrics = evaluate(loaded.transform(test))
    assert rows == 50
    assert metrics["MAE_minutes"] == evaluation["metrics"]["MAE_minutes"]
    assert metrics["RMSE_minutes"] == evaluation["metrics"]["RMSE_minutes"]
