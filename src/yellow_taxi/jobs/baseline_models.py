import argparse
import json
from pathlib import Path

from pyspark.sql import SparkSession

from yellow_taxi.modeling.baselines import evaluate_baselines
from yellow_taxi.modeling.cli import add_data_arguments, validate_data_arguments
from yellow_taxi.modeling.data import read_model_trips


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    add_data_arguments(parser)
    parser.add_argument("--output", type=Path, help="Local JSON results file")
    args = parser.parse_args(argv)
    validate_data_arguments(parser, args)
    if args.output is None:
        args.output = Path("results") / f"baseline_prepared_test_{args.test_year or 'all'}.json"
    return args


def run(spark, args):
    train = read_model_trips(spark, args, "train")
    test = read_model_trips(spark, args, "test")
    return {
        "training_input": args.cleaned, "test_path": args.test_path, "test_year": args.test_year,
        "evaluation_split": "external_test",
        "sample_fraction": args.sample,
        **evaluate_baselines(train, test)
    }


def main(argv=None):
    args = parse_args(argv)
    spark = SparkSession.builder.appName(
        "nyc-taxi-baselines"
    ).getOrCreate()
    try:
        report = run(spark, args)
    finally:
        spark.stop()

    print("\n=== BASELINE RESULTS ===")
    print(json.dumps(report, indent=2))

    # STEP 8: Save results locally
    output_path = args.output
    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )
    output_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8"
    )
    print("Saved metrics:", output_path)


if __name__ == "__main__":
    main()
