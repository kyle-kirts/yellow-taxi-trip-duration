from pyspark.sql import functions as F

from yellow_taxi.dataset import LABEL, load_prepared
from yellow_taxi.modeling.vectors import VECTOR, model_feature_inputs, model_vectors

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


def vectorize(trips, weather, keep=()):
    columns = list(dict.fromkeys([LABEL, *model_feature_inputs(weather), *keep]))
    missing = sorted(set(columns) - set(trips.columns))
    if missing:
        raise ValueError(f"Missing prepared columns: {', '.join(missing)}. "
                         "Use current prepared data; --weather off needs only taxi features.")
    return model_vectors(trips.select(*columns), weather)


def prepare_vectors(trips, args, training, keep=()):
    use_weather = args.weather == "on"
    keys = [*(["fold"] if training else []), *keep]
    frame = vectorize(trips, use_weather, keep=keys)
    columns = [*keys, "PULocationID", "DOLocationID", "is_rush_hour", LABEL, VECTOR]
    if use_weather:
        columns.append("weather_missing")
    return frame.select(*columns)
