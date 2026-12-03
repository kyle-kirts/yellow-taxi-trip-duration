from pyspark.sql import functions as F

from yellow_taxi.dataset import N_FOLDS


def fold_counts(trips):
    missing = [F.sum("weather_missing").alias("n_missing")] if "weather_missing" in trips.columns else []
    rows = trips.groupBy("fold").agg(F.count("*").alias("n"), *missing).collect()
    counts = {r.fold: r.n for r in rows}
    if set(counts) != set(range(N_FOLDS)):
        raise ValueError(f"Expected folds 0 through {N_FOLDS - 1}, found {counts}. "
                         "Check the prepared train root and sample size.")
    return counts, sum(r.n_missing for r in rows) if missing else None
