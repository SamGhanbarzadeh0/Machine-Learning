"""Multiclass classification from independently trained binary SVMs."""

from math import isfinite
from numbers import Real

from svm import BinarySVM


class MultiClassSVM:
    def __init__(self, strategy="ovo", **svm_options):
        if strategy not in ("ovo", "ovr"):
            raise ValueError("strategy must be 'ovo' or 'ovr'.")
        self.strategy = strategy
        self.svm_options = svm_options

    def fit(self, X, y):
        if any(label is None or (isinstance(label, Real) and not isfinite(label))
               for label in y):
            raise ValueError("Labels must be finite.")
        self.classes_ = sorted(set(y))
        if len(self.classes_) < 2 or len(X) != len(y):
            raise ValueError("At least two classes and matching X/y are required.")

        self.models_ = []
        if self.strategy == "ovo":
            for index, class_a in enumerate(self.classes_):
                for class_b in self.classes_[index + 1:]:
                    indices = [i for i, label in enumerate(y)
                               if label in (class_a, class_b)]
                    model = BinarySVM(**self.svm_options).fit(
                        [X[i] for i in indices], [y[i] for i in indices]
                    )
                    self.models_.append((class_a, class_b, model))
        else:
            for target in self.classes_:
                binary_labels = [1 if label == target else -1 for label in y]
                model = BinarySVM(**self.svm_options).fit(X, binary_labels)
                self.models_.append((target, None, model))
        return self

    def predict(self, X):
        if not hasattr(self, "models_"):
            raise RuntimeError("Fit classifier before prediction.")

        scores = [[0.0] * len(self.classes_) for _ in X]
        if self.strategy == "ovr":
            for index, (_, _, model) in enumerate(self.models_):
                for i, decision in enumerate(model.decision_function(X)):
                    scores[i][index] = decision
            return [self.classes_[max(range(len(row)), key=lambda i: row[i])]
                    for row in scores]

        votes = [[0] * len(self.classes_) for _ in X]
        for class_a, class_b, model in self.models_:
            index_a = self.classes_.index(class_a)
            index_b = self.classes_.index(class_b)
            for i, decision in enumerate(model.decision_function(X)):
                votes[i][index_b if decision >= 0 else index_a] += 1
                # A margin comparison only breaks an equal vote count.
                scores[i][index_b] += decision
                scores[i][index_a] -= decision

        predictions = []
        for i in range(len(X)):
            winner = max(range(len(self.classes_)),
                         key=lambda k: (votes[i][k], scores[i][k]))
            predictions.append(self.classes_[winner])
        return predictions
