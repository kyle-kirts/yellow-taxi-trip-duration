import math

from pyspark.sql import functions as F

from yellow_taxi.dataset import LABEL
from yellow_taxi.modeling.vectors import PREDICTION


def evaluate(predictions, by_rush_hour=False):
    error = F.col(PREDICTION) - F.col(LABEL)
    aggregates = (
        F.count("*").alias("rows"),
        F.avg(F.abs(error)).alias("mae"),
        F.avg(error * error).alias("mse"),
        F.var_pop(LABEL).alias("duration_variance"),
        F.sum((F.abs(error) <= 5.0).cast("long")).alias("within_five"),
    )
    if by_rush_hour:
        groups = (predictions.rollup("is_rush_hour")
                  .agg(F.grouping("is_rush_hour").alias("overall"), *aggregates).collect())
        overall = next(row for row in groups if row.overall)
        rows, metrics = _metrics(overall)
        metrics["by_rush_hour"] = {
            {0: "off_peak", 1: "rush_hour"}.get(row.is_rush_hour, "unknown"):
                {"rows": row.rows, **_metrics(row)[1]}
            for row in groups if not row.overall
        }
        return rows, metrics
    return _metrics(predictions.agg(*aggregates).first())


def _metrics(summary):
    if summary.rows == 0:
        raise ValueError("No evaluation trips; check the prepared test root and sample size.")
    variance = summary.duration_variance
    return summary.rows, {
        "MAE_minutes": round(summary.mae, 4),
        "RMSE_minutes": round(math.sqrt(summary.mse), 4),
        "R2": round(1.0 - summary.mse / variance, 6) if variance > 0 else None,
        "within_5_minutes_count": summary.within_five,
        "within_5_minutes_pct": round(100.0 * summary.within_five / summary.rows, 4),
    }
