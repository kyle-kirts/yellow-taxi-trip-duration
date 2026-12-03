import math

from pyspark.ml.regression import LinearRegression

from yellow_taxi.dataset import LABEL
from yellow_taxi.modeling.vectors import PREDICTION, VECTOR


def linear_estimator(reg_param):
    if not math.isfinite(reg_param) or reg_param < 0:
        raise ValueError("reg_param must be finite and nonnegative")
    return LinearRegression(
        featuresCol=VECTOR, labelCol=LABEL, predictionCol=PREDICTION,
        regParam=reg_param, elasticNetParam=0.0,
        fitIntercept=True, standardization=True,
        solver="l-bfgs", maxIter=100, tol=1e-6,
    )
