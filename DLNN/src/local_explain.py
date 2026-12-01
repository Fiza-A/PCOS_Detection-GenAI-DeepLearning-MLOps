"""Per-request explanation for the frozen DLNN using integrated gradients.

Phase 3.5 SHAP explains the fixed test set. For a live web/agent request we
need a fast, dependency-light explanation of ONE new record, so this module uses
integrated gradients in probability space:

    attribution_i = (x_i - b_i) * mean_alpha dP/dx_i (b + alpha (x - b))

The baseline ``b`` is the preprocessed "all inputs unknown" record, i.e. the
training-fitted medians (numerical) and most-frequent categories (categorical),
so attributions answer: "how did this person's values move the probability away
from a typical training-set profile?". Their sum approximates
P(x) - P(baseline) (the completeness property), which is reported as a check.

The frozen checkpoint and fitted preprocessor are only read, never modified.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch

IG_STEPS = 64


def _group_transformed_features(feature_names: list[str], numerical: list[str], categorical: list[str]) -> list[str]:
    """Map each transformed column (e.g. 'categorical__Blood Group_15') to its raw source column."""
    owners: list[str] = []
    by_length = sorted(categorical, key=len, reverse=True)
    for name in feature_names:
        if name.startswith("numeric__"):
            source = name[len("numeric__"):]
            if source not in numerical:
                raise ValueError(f"Unrecognised numeric transformed feature: {name}")
            owners.append(source)
        elif name.startswith("categorical__"):
            rest = name[len("categorical__"):]
            match = next((col for col in by_length if rest.startswith(col + "_")), None)
            if match is None:
                raise ValueError(f"Unrecognised categorical transformed feature: {name}")
            owners.append(match)
        else:
            raise ValueError(f"Transformed feature has an unexpected prefix: {name}")
    return owners


class LocalExplainer:
    """Wraps a loaded ``PCOSPredictor`` (model + fitted preprocessor)."""

    def __init__(self, predictor: Any, steps: int = IG_STEPS) -> None:
        self.predictor = predictor
        self.steps = steps
        self.owners = _group_transformed_features(
            predictor.feature_names, predictor.numerical_features, predictor.categorical_features
        )
        blank = pd.DataFrame([{name: np.nan for name in predictor.input_features}], columns=predictor.input_features)
        self.baseline = np.asarray(predictor.preprocessor.transform(blank), dtype=np.float32)
        self.baseline_probability = self._probability(self.baseline)

    def _probability(self, matrix: np.ndarray) -> float:
        with torch.inference_mode():
            return float(torch.sigmoid(self.predictor.model(torch.as_tensor(matrix))).reshape(-1)[0])

    def explain_matrix(self, matrix: np.ndarray) -> dict[str, Any]:
        model = self.predictor.model
        if model.training:
            raise RuntimeError("Model must be in evaluation mode for explanations.")
        x = torch.as_tensor(matrix, dtype=torch.float32)
        b = torch.as_tensor(self.baseline, dtype=torch.float32)
        alphas = torch.linspace(1.0 / self.steps, 1.0, self.steps).reshape(-1, 1)
        path = (b + alphas * (x - b)).detach().requires_grad_(True)
        with torch.enable_grad():
            probabilities = torch.sigmoid(model(path)).sum()
            (gradients,) = torch.autograd.grad(probabilities, path)
        attributions = ((x - b) * gradients.mean(dim=0, keepdim=True)).detach().numpy().reshape(-1)

        per_source: dict[str, float] = {}
        for owner, value in zip(self.owners, attributions, strict=True):
            per_source[owner] = per_source.get(owner, 0.0) + float(value)

        probability = self._probability(matrix)
        total = float(sum(per_source.values()))
        return {
            "method": "integrated_gradients",
            "output_space": "P(PCOS = 1)",
            "baseline_description": "Training-set medians (numerical) and most frequent categories (categorical)",
            "baseline_probability": self.baseline_probability,
            "probability": probability,
            "sum_of_contributions": total,
            "completeness_gap": probability - self.baseline_probability - total,
            "contributions": dict(sorted(per_source.items(), key=lambda item: -abs(item[1]))),
        }

    def explain(self, values: dict[str, Any]) -> dict[str, Any]:
        return self.explain_matrix(self.predictor.transform_record(values))
