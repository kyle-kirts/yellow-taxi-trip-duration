from xgboost.spark import SparkXGBRegressor

from yellow_taxi.dataset import LABEL
from yellow_taxi.modeling.data import SEED
from yellow_taxi.modeling.vectors import PREDICTION, VECTOR, model_feature_names


def xgboost_estimator(params, workers):
    return SparkXGBRegressor(features_col=VECTOR, label_col=LABEL, prediction_col=PREDICTION,
                             num_workers=workers, random_state=SEED, tree_method="hist",
                             objective="reg:squarederror",
                             subsample=0.8, colsample_bytree=0.8, **params)


def xgboost_weights(model, weather):
    """Total gain per vector slot (XGBoost names slots f0, f1, ...), normalized to sum to 1."""
    gains = model.get_booster().get_score(importance_type="total_gain")
    weights = [0.0] * len(model_feature_names(weather))
    for key, gain in gains.items():
        weights[int(key.removeprefix("f"))] = float(gain)
    total = sum(weights)
    return [weight / total for weight in weights] if total else weights
