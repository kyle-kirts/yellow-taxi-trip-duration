from pyspark.sql import functions as F

from yellow_taxi.dataset import load_prepared

SEED = 42


def read_model_trips(spark, args, mode):
    """Read one prepared root on demand so selection can finish before opening test."""
    path = args.cleaned if mode == "train" else args.test_path
    trips = load_prepared(spark, mode=mode, path=path)
    partition = "fold" if mode == "train" else "year"
    if partition not in trips.columns:
        raise ValueError(f"Expected '{partition}' in prepared {mode} root {path}")
    if mode == "test" and args.test_year is not None:
        trips = trips.filter(F.col("year") == args.test_year)
    if args.sample < 1:
        trips = trips.sample(False, args.sample, seed=SEED)
    return trips
