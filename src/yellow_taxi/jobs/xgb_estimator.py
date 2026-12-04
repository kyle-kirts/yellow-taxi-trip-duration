from datetime import datetime

from pyspark.sql import SparkSession
from xgboost.spark import SparkXGBRegressorModel

from yellow_taxi.dataset import add_features, load_zone_centroids, load_zone_lookup
from yellow_taxi.modeling.vectors import PREDICTION, model_vectors

MODEL_PATH = "/yellow-taxi/models/xgboost_final/"

TRIPS = [
    (161, 132, datetime(2025, 6, 13, 17, 30)),
    (236, 237, datetime(2025, 3, 4, 8, 15)),
    (138, 230, datetime(2025, 11, 9, 23, 0)),
    (120, 120, datetime(2024, 8, 1, 12, 3, 5)),
    (120, 167, datetime(2027, 12, 4, 5, 3)),
    (138, 230, datetime(1938, 4, 2, 1, 6)),
]

def predict(spark, model, centroids, lookup, pickup_zone, dropoff_zone, pickup_time):
    trip = spark.createDataFrame([(pickup_zone, dropoff_zone, pickup_time)],
                                 "PULocationID int, DOLocationID int, tpep_pickup_datetime timestamp")
    features = add_features(trip, centroids, lookup)
    return model.transform(model_vectors(features, weather=False)).first()[PREDICTION]

def main(argv=None):
    spark = SparkSession.builder.appName("nyc-taxi-predict").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    try:
        model = SparkXGBRegressorModel.load(MODEL_PATH)
        centroids, lookup = load_zone_centroids(spark), load_zone_lookup(spark)
        for pickup, dropoff, when in TRIPS:
            minutes = predict(spark, model, centroids, lookup, pickup, dropoff, when)
            print(f"{pickup:3} -> {dropoff:3} at {when:%a %Y-%m-%d %H:%M}: {minutes:6.1f} min", flush=True)
    finally:
        spark.stop()

if __name__ == "__main__":
    main()