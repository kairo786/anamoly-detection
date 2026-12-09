"""A small Gaussian Naive Bayes classifier using NumPy, with JSON parameters."""

import numpy as np


MODEL_FEATURES = (
    "recent_upper_speed", "upper_excursion", "recent_leg_speed", "knee_angle",
    "knee_excursion", "foot_image_excursion", "hip_displacement", "arm_angle",
)


def transform_features(values, transform="log1p"):
    """Use fixed transforms, with no statistics estimated from validation data."""
    transformed = np.asarray(values, dtype=float).copy()
    for index, name in enumerate(MODEL_FEATURES):
        if name in ("knee_angle", "arm_angle") or (name == "knee_excursion" and transform == "log1p"):
            transformed[..., index] /= 180.0
        elif transform == "log":
            scale = 180.0 if name == "knee_excursion" else 1.0
            transformed[..., index] = np.log(np.maximum(transformed[..., index], 0) / scale + 0.001)
        else:
            transformed[..., index] = np.log1p(np.maximum(transformed[..., index], 0))
    return transformed


class GaussianNaiveBayes:
    def __init__(self, classes, variance_floor=0.01, transform="log1p"):
        self.classes = tuple(classes)
        self.variance_floor = variance_floor
        if transform not in ("log1p", "log"):
            raise ValueError("Unknown feature transform")
        self.transform = transform
        self.means = None
        self.variances = None

    def fit(self, values, labels):
        values = transform_features(values, self.transform)
        labels = np.asarray(labels)
        if values.ndim != 2 or values.shape[1] != len(MODEL_FEATURES):
            raise ValueError("Training matrix has the wrong feature dimensions")
        if len(values) != len(labels) or not len(values):
            raise ValueError("Training values and labels must have equal nonzero length")
        if set(labels) - set(self.classes):
            raise ValueError("Unexpected training class")
        if not np.isfinite(self.variance_floor) or self.variance_floor <= 0:
            raise ValueError("Variance floor must be positive and finite")
        # The floor uses DEVELOPMENT observations only and avoids zero variance.
        global_variance = np.nanvar(values, axis=0)
        if not np.isfinite(global_variance).all():
            raise ValueError("A feature has no usable development observations")
        floor = np.maximum(global_variance * self.variance_floor, 1e-6)
        means, variances = [], []
        self.training_counts = {}
        for label in self.classes:
            group = values[labels == label]
            if len(group) < 3 or np.any(np.isfinite(group).sum(axis=0) < 3):
                raise ValueError(f"Insufficient labelled observations for {label}")
            means.append(np.nanmean(group, axis=0))
            variances.append(np.maximum(np.nanvar(group, axis=0), floor))
            self.training_counts[label] = len(group)
        self.means = np.asarray(means)
        self.variances = np.asarray(variances)
        return self

    def probabilities(self, values):
        """Marginalize missing features; return None if too little is observed."""
        if self.means is None:
            raise ValueError("The statistical model has not been fitted")
        transformed = transform_features(values, self.transform)
        if transformed.shape != (len(MODEL_FEATURES),):
            raise ValueError("Prediction has the wrong feature dimensions")
        observed = np.isfinite(transformed)
        if observed.sum() < 4:
            return None
        variance = self.variances[:, observed]
        difference = transformed[observed] - self.means[:, observed]
        # Equal class priors prevent long videos from creating a majority prior.
        log_likelihood = -0.5 * np.sum(np.log(2 * np.pi * variance) + difference ** 2 / variance, axis=1)
        shifted = np.exp(log_likelihood - np.max(log_likelihood))
        return shifted / shifted.sum()

    def to_dict(self):
        if self.means is None:
            raise ValueError("Cannot save an unfitted model")
        return {"classes": list(self.classes), "features": list(MODEL_FEATURES),
                "means": self.means.tolist(), "variances": self.variances.tolist(),
                "variance_floor": self.variance_floor, "class_prior": "uniform",
                "training_counts": self.training_counts, "transform": self.transform}

    @classmethod
    def from_dict(cls, payload):
        if tuple(payload["features"]) != MODEL_FEATURES:
            raise ValueError("Saved model feature schema does not match this implementation")
        transform = payload["transform"]
        if transform == "log1p_movement_angles_divided_by_180":
            transform = "log1p"
        model = cls(payload["classes"], payload["variance_floor"], transform)
        model.means = np.asarray(payload["means"], dtype=float)
        model.variances = np.asarray(payload["variances"], dtype=float)
        shape = (len(model.classes), len(MODEL_FEATURES))
        if model.means.shape != shape or model.variances.shape != shape:
            raise ValueError("Invalid saved parameter dimensions")
        if not np.isfinite(model.means).all() or not np.isfinite(model.variances).all() or np.any(model.variances <= 0):
            raise ValueError("Invalid saved Gaussian parameters")
        model.training_counts = payload["training_counts"]
        return model
