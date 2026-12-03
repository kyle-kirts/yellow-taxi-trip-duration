"""Tune XGBoost on prepared month folds, then score the separate prepared test data.

Runs the same data path, folds, seeds and evaluation as train_models.py, so its
results compare directly with that job's results.
"""

import argparse
import math
from contextlib import ExitStack
from itertools import product
from pathlib import Path
from statistics import mean
from time import perf_counter

from pyspark import StorageLevel
from pyspark.sql import SparkSession, functions as F
from xgboost.spark import SparkXGBRegressor

from yellow_taxi.dataset import LABEL, N_FOLDS
from yellow_taxi.jobs.baseline_models import SEED, add_data_arguments, read_model_trips, validate_data_arguments
from yellow_taxi.jobs.train_linear import evaluate, write_report
from yellow_taxi.jobs.train_models import DEFAULT_TUNE_SAMPLE, DEFAULT_WEATHER, fold_counts, prepare_vectors
from yellow_taxi.linear_regression import PREDICTION, VECTOR, model_feature_inputs, model_feature_names

MODEL = "xgboost"
XGB_TREES = [200, 500, 1000]
XGB_DEPTHS = [6, 10, 14]
XGB_LEARNING_RATES = [0.1, .05]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--cv-only", action="store_true", help="Stop after four-fold validation, before opening test data")
    parser.add_argument("--tune-sample", type=float, default=DEFAULT_TUNE_SAMPLE, help="Fraction of sampled training trips used in CV")
    parser.add_argument("--weather", choices=("on", "off"), default=DEFAULT_WEATHER)
    parser.add_argument("--xgb-trees", type=int, nargs="+", default=XGB_TREES, help="XGBoost boosting rounds")
    parser.add_argument("--xgb-depths", type=int, nargs="+", default=XGB_DEPTHS)
    parser.add_argument("--xgb-learning-rates", type=float, nargs="+", default=XGB_LEARNING_RATES)
    parser.add_argument("--xgb-workers", type=int,
                        help="Parallel XGBoost workers (default: Spark default parallelism)")
    parser.add_argument("--output", type=Path, help="Local JSON results file")
    args = parser.parse_args(argv)
    validate_data_arguments(parser, args)
    if not 0 < args.tune_sample <= 1:
        parser.error("--tune-sample must be in (0, 1]")
    if min(args.xgb_trees) < 1 or min(args.xgb_depths) < 1:
        parser.error("--xgb-trees and --xgb-depths must be positive")
    if any(not math.isfinite(x) or not 0 < x <= 1 for x in args.xgb_learning_rates):
        parser.error("--xgb-learning-rates must be in (0, 1]")
    if args.xgb_workers is not None and args.xgb_workers < 1:
        parser.error("--xgb-workers must be positive")
    return args


def estimator(params, workers):
    return SparkXGBRegressor(features_col=VECTOR, label_col=LABEL, prediction_col=PREDICTION,
                             num_workers=workers, random_state=SEED, tree_method="hist",
                             objective="reg:squarederror",
                             subsample=0.8, colsample_bytree=0.8, **params)


def tune(training, args):
    trials = [{"model": MODEL, "params": {"n_estimators": trees, "max_depth": depth, "learning_rate": rate},
               "fold_metrics": []}
              for trees, depth, rate in product(sorted(set(args.xgb_trees)), sorted(set(args.xgb_depths)),
                                                sorted(set(args.xgb_learning_rates)))]
    error = F.col(PREDICTION) - F.col(LABEL)
    for fold in range(N_FOLDS):
        train = training.filter(F.col("fold") != fold)
        valid = training.filter(F.col("fold") == fold)
        for trial in trials:
            started = perf_counter()
            model = estimator(trial["params"], args.xgb_workers).fit(train)
            fit_seconds = perf_counter() - started
            row = model.transform(valid).agg(F.avg(F.abs(error)), F.sqrt(F.avg(error * error))).first()
            trial["fold_metrics"].append({"fold": fold, "MAE_minutes": row[0], "RMSE_minutes": row[1],
                                          "fit_seconds": round(fit_seconds, 3)})
            print(f"fold={fold} {trial['model']} {trial['params']} RMSE={row[1]:.4f} MAE={row[0]:.4f}",
                  flush=True)
    for trial in trials:
        for metric in ("MAE_minutes", "RMSE_minutes"):
            trial[f"mean_{metric}"] = mean(fold[metric] for fold in trial["fold_metrics"])
    # Squared-error training, so select on the matching metric: lowest mean validation RMSE.
    return trials, {MODEL: min(trials, key=lambda trial: trial["mean_RMSE_minutes"])["params"]}


def grouped_importance(weights, weather):
    """Sum per-vector-slot importance weights into the prepared input they came from."""
    grouped = dict.fromkeys(model_feature_inputs(weather), 0.0)
    for name, weight in zip(model_feature_names(weather), weights, strict=True):
        source = name.split("=")[0]
        if source not in grouped:
            source = source.rsplit("_", 1)[0]
        grouped[source] += float(weight)
    return dict(sorted(grouped.items(), key=lambda item: item[1], reverse=True))


def xgboost_weights(model, weather):
    """Total gain per vector slot (XGBoost names slots f0, f1, ...), normalized to sum to 1."""
    gains = model.get_booster().get_score(importance_type="total_gain")
    weights = [0.0] * len(model_feature_names(weather))
    for key, gain in gains.items():
        weights[int(key.removeprefix("f"))] = float(gain)
    total = sum(weights)
    return [weight / total for weight in weights] if total else weights


def run(spark, args):
    args.xgb_workers = args.xgb_workers or spark.sparkContext.defaultParallelism
    print(f"Reading {args.cleaned}; sample={args.sample:g}; weather={args.weather}; "
          f"xgb_workers={args.xgb_workers}", flush=True)
    with ExitStack() as stack:
        def cache(frame):
            frame.persist(StorageLevel.MEMORY_AND_DISK)
            stack.callback(frame.unpersist)
            return frame

        training = cache(prepare_vectors(read_model_trips(spark, args, "train"), args, training=True))
        counts, train_missing = fold_counts(training)
        cv_trips = training
        cv_counts = counts
        if args.tune_sample < 1:
            cv_trips = cache(training.sample(False, args.tune_sample, seed=SEED + 1))
            cv_counts, _ = fold_counts(cv_trips)
        print(f"Training rows by fold: {counts}; CV rows by fold: {cv_counts}", flush=True)
        trials, selected = tune(cv_trips, args)
        print(f"Selected parameters: {selected}", flush=True)
        if args.tune_sample < 1:
            cv_trips.unpersist()
        best = min(trials, key=lambda trial: trial["mean_RMSE_minutes"])
        report = {
            "training_input": args.cleaned,
            "evaluation_split": "cross_validation" if args.cv_only else "external_test",
            "sample_fraction": args.sample, "sampling_seed": SEED, "tune_sample_fraction": args.tune_sample,
            "weather": args.weather, "feature_columns": model_feature_inputs(args.weather == "on"),
            "selection_metric": "Lowest mean validation RMSE across prepared month folds",
            "xgb_workers": args.xgb_workers,
            "cv_rows_by_fold": cv_counts, "cv_trials": trials, "selected_params": selected,
            "lowest_cv_rmse": {key: best[key] for key in ("model", "params", "mean_RMSE_minutes")},
        }
        if args.cv_only:
            return report

        evaluation = cache(prepare_vectors(read_model_trips(spark, args, "test"), args, training=False))
        missing = [F.sum("weather_missing")] if args.weather == "on" else []
        eval_stats = evaluation.agg(F.count("*"), *missing).first()
        if not eval_stats[0]:
            raise ValueError("No evaluation trips; check the prepared test root, test year and sample size.")
        print(f"Evaluation rows: {eval_stats[0]}", flush=True)
        params = selected[MODEL]
        print(f"Fitting final {MODEL}: {params}", flush=True)
        started = perf_counter()
        model = estimator(params, args.xgb_workers).fit(training)
        fit_seconds = {MODEL: round(perf_counter() - started, 3)}
        rows, scores = evaluate(model.transform(evaluation), by_rush_hour=True)
        if rows != eval_stats[0]:
            raise RuntimeError(f"{MODEL} scored a different number of evaluation rows")
        scores["importance_by_input"] = grouped_importance(
            xgboost_weights(model, args.weather == "on"), args.weather == "on")
    report.update({
        "holdout": {"test_path": args.test_path, "test_year": args.test_year},
        "weather_missing_rows": ({"training": train_missing, "evaluation": eval_stats[1]}
                                 if args.weather == "on" else None),
        "evaluation": {"train_rows": sum(counts.values()), "evaluation_rows": rows,
                       "fit_seconds": fit_seconds, "models": {MODEL: scores}},
    })
    return report


def main(argv=None):
    args = parse_args(argv)
    spark = SparkSession.builder.appName("nyc-taxi-xgboost").getOrCreate()
    try:
        report = run(spark, args)
    finally:
        spark.stop()
    period = "cv" if args.cv_only else f"prepared_test_{args.test_year or 'all'}"
    write_report(report, args.output or Path(f"results/xgboost_{period}_weather_{args.weather}.json"))
    if args.cv_only:
        return
    print("\nModel                         MAE (min)  RMSE (min)")
    for name, score in report["evaluation"]["models"].items():
        print(f"{name:30} {score['MAE_minutes']:9.4f} {score['RMSE_minutes']:11.4f}")


if __name__ == "__main__":
    main()
