import argparse
from pathlib import Path
from time import perf_counter

from pyspark import StorageLevel
from pyspark.sql import SparkSession, functions as F

from yellow_taxi.dataset import LABEL
from yellow_taxi.modeling.cli import add_data_arguments, validate_data_arguments
from yellow_taxi.modeling.cv import fold_counts
from yellow_taxi.modeling.data import SEED, prepare_vectors, read_model_trips
from yellow_taxi.modeling.importance import grouped_importance
from yellow_taxi.modeling.metrics import evaluate
from yellow_taxi.modeling.reporting import write_report
from yellow_taxi.modeling.vectors import PREDICTION, model_feature_inputs
from yellow_taxi.modeling.xgb import xgboost_estimator, xgboost_weights

MODEL = "xgboost"
FINAL_PARAMS = {"n_estimators": 1000, "max_depth": 10, "learning_rate": 0.05}
MODEL_PATH = "/yellow-taxi/models/xgboost_final/"
RESULTS_DIR = Path("results")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.set_defaults(sample=1.0)
    parser.add_argument("--xgb-workers", type=int,
                        help="Parallel XGBoost workers (default: Spark default parallelism)")
    args = parser.parse_args(argv)
    validate_data_arguments(parser, args)
    if args.xgb_workers is not None and args.xgb_workers < 1:
        parser.error("--xgb-workers must be positive")
    args.weather = "off"
    return args


def run(spark, args):
    args.xgb_workers = args.xgb_workers or spark.sparkContext.defaultParallelism
    params = dict(FINAL_PARAMS)
    print(f"Reading {args.cleaned}; sample={args.sample:g}; xgb_workers={args.xgb_workers}", flush=True)
    # Not cached: a full-data in-memory cache overflows the 1 GB executor heaps. The parquet is re-read for the fit.
    training = prepare_vectors(read_model_trips(spark, args, "train"), args, training=True)
    counts, _ = fold_counts(training)
    print(f"Training rows by fold: {counts}", flush=True)
    print(f"Fitting final {MODEL}: {params}", flush=True)
    started = perf_counter()
    model = xgboost_estimator(params, args.xgb_workers).fit(training)
    fit_seconds = round(perf_counter() - started, 3)
    model.write().overwrite().save(MODEL_PATH)
    print(f"Saved model: {MODEL_PATH}", flush=True)

    test = prepare_vectors(read_model_trips(spark, args, "test"), args, training=False, keep=["year"])
    # Disk only, so the predictions are computed once for every metric below without filling the heap.
    scored = model.transform(test).select("year", "is_rush_hour", LABEL, PREDICTION).persist(StorageLevel.DISK_ONLY)
    try:
        rows, metrics = evaluate(scored, by_rush_hour=True)
        years = sorted(row.year for row in scored.select("year").distinct().collect())
        by_year = {}
        for year in years:
            year_rows, year_metrics = evaluate(scored.filter(F.col("year") == year))
            by_year[str(year)] = {"rows": year_rows, **year_metrics}
    finally:
        scored.unpersist()
    return {
        "model": MODEL, "params": params,
        "training_input": args.cleaned, "sample_fraction": args.sample, "sampling_seed": SEED,
        "weather": args.weather, "feature_columns": model_feature_inputs(False),
        "xgb_workers": args.xgb_workers, "model_path": MODEL_PATH,
        "train_rows": sum(counts.values()), "train_rows_by_fold": counts, "fit_seconds": fit_seconds,
        "holdout": {"test_path": args.test_path, "test_year": args.test_year},
        "evaluation": {
            "evaluation_rows": rows, "metrics": metrics, "by_year": by_year,
            "importance_by_input": grouped_importance(xgboost_weights(model, False), False),
        },
    }


def main(argv=None):
    args = parse_args(argv)
    spark = SparkSession.builder.appName("nyc-taxi-xgboost-final").getOrCreate()
    try:
        report = run(spark, args)
    finally:
        spark.stop()
    write_report(report, RESULTS_DIR / f"xgboost_final_prepared_test_{args.test_year or 'all'}.json")
    evaluation = report["evaluation"]
    print("\nTest set     MAE (min)  RMSE (min)")
    for name, score in [("all", evaluation["metrics"]), *evaluation["by_year"].items()]:
        print(f"{name:10} {score['MAE_minutes']:11.4f} {score['RMSE_minutes']:11.4f}")


if __name__ == "__main__":
    main()
