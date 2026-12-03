import math

import pytest

from yellow_taxi.dataset import N_FOLDS
from yellow_taxi.jobs.train_linear import parse_args, run
from yellow_taxi.linear_regression import FEATURES, LABEL, PREDICTION
from yellow_taxi.modeling.metrics import evaluate


def test_error_metrics_count_both_five_minute_boundaries(spark):
    # Signed errors are -5, +5, +6 and 0 minutes.
    predictions = spark.createDataFrame(
        [(10.0, 5.0), (20.0, 25.0), (30.0, 36.0), (40.0, 40.0)],
        [LABEL, PREDICTION],
    )
    rows, metrics = evaluate(predictions)
    assert rows == 4
    assert metrics["MAE_minutes"] == 4.0
    assert metrics["RMSE_minutes"] == pytest.approx(math.sqrt(86 / 4), abs=0.00005)
    assert metrics["R2"] == pytest.approx(1 - 86 / 500)
    assert metrics["within_5_minutes_count"] == 3
    assert metrics["within_5_minutes_pct"] == 75.0


@pytest.fixture(scope="module")
def prepared_roots(spark, tmp_path_factory):
    def trip(distance, minutes, **partition):
        features = dict.fromkeys(FEATURES, 0.0)
        features["zone_distance_mi"] = distance
        return {**features, **partition, LABEL: minutes,
                "PULocationID": 1, "DOLocationID": 1, "pickup_dow": 1, "pickup_month": 1}

    # Training trips follow duration = 6 + 2 * distance exactly, spread over every fold.
    train = [trip(float(i), 6.0 + 2 * i, fold=i % N_FOLDS) for i in range(12)]
    test = [trip(1.0, 8.0, year=2023), trip(3.0, 12.0, year=2026), trip(5.0, 16.0, year=2026)]
    root = tmp_path_factory.mktemp("linear")
    train_uri, test_uri = (root / "train").as_uri(), (root / "test").as_uri()
    spark.createDataFrame(train).write.partitionBy("fold").parquet(train_uri)
    spark.createDataFrame(test).write.partitionBy("year").parquet(test_uri)
    return train_uri, test_uri


@pytest.mark.parametrize("strength,model_name", [
    (0.0, "ordinary_linear_regression"),
    (0.1, "ridge_regression"),
])
def test_fit_on_training_folds_and_score_the_test_root(spark, prepared_roots, strength, model_name):
    train_uri, test_uri = prepared_roots
    args = parse_args([
        "--cleaned", train_uri, "--test-path", test_uri, "--sample", "1",
        "--reg-param", str(strength), "--weather", "off",
    ])
    report = run(spark, args)
    assert report["model"] == model_name
    assert report["evaluation_split"] == "external_test"
    assert report["train_rows"] == 12
    assert report["evaluation_rows"] == 3
    slope = report["coefficients_by_feature"]["zone_distance_mi"]
    if strength == 0:
        assert slope == pytest.approx(2.0, abs=0.0001)
        assert report["metrics"]["MAE_minutes"] == pytest.approx(0, abs=0.0001)
    else:
        assert 0 < slope < 2.0


def test_test_year_limits_scoring_to_that_year(spark, prepared_roots):
    train_uri, test_uri = prepared_roots
    args = parse_args(["--cleaned", train_uri, "--test-path", test_uri, "--sample", "1",
                       "--weather", "off", "--test-year", "2026"])
    report = run(spark, args)
    assert report["test_year"] == 2026
    assert report["evaluation_rows"] == 2
