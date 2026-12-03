from yellow_taxi.modeling.vectors import model_feature_inputs, model_feature_names


def grouped_importance(weights, weather):
    """Sum per-vector-slot importance weights into the prepared input they came from."""
    grouped = dict.fromkeys(model_feature_inputs(weather), 0.0)
    for name, weight in zip(model_feature_names(weather), weights, strict=True):
        source = name.split("=")[0]
        if source not in grouped:
            source = source.rsplit("_", 1)[0]
        grouped[source] += float(weight)
    return dict(sorted(grouped.items(), key=lambda item: item[1], reverse=True))
