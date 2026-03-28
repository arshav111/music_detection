"""
ml_classifier.py
================
Trains and evaluates a machine learning model to classify tempo into:
    slow   →  BPM  50 – 89
    medium →  BPM  90 – 119
    fast   →  BPM 120 – 180

Model pipeline
--------------
  StandardScaler  →  Random Forest Classifier

A Random Forest is chosen because:
  - It handles mixed feature scales inherently
  - Feature importance is built-in (great for reporting)
  - No hyperparameter sensitivity as severe as SVM
  - Robust to a small dataset

We also benchmark against:
  - Support Vector Machine (RBF kernel)
  - K-Nearest Neighbours
  - Gradient Boosting
"""

import os
import numpy as np
import joblib

from sklearn.pipeline       import Pipeline
from sklearn.preprocessing  import StandardScaler, LabelEncoder
from sklearn.ensemble       import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm            import SVC
from sklearn.neighbors      import KNeighborsClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics        import (classification_report, confusion_matrix,
                                    accuracy_score)


# ── Constants ─────────────────────────────────────────────────────────────────

LABEL_ORDER    = ['slow', 'medium', 'fast']
MODEL_PATH     = os.path.join(os.path.dirname(__file__), '..', 'models',
                               'tempo_classifier.pkl')


# ── Model factory ─────────────────────────────────────────────────────────────

def _build_classifiers() -> dict[str, Pipeline]:
    """Return a dict of named scikit-learn pipelines to benchmark."""
    return {
        'Random Forest': Pipeline([
            ('scaler', StandardScaler()),
            ('clf',    RandomForestClassifier(
                            n_estimators=200,
                            max_depth=None,
                            min_samples_leaf=2,
                            class_weight='balanced',
                            random_state=42)),
        ]),
        'SVM (RBF)': Pipeline([
            ('scaler', StandardScaler()),
            ('clf',    SVC(kernel='rbf', C=10.0, gamma='scale',
                           class_weight='balanced',
                           probability=True, random_state=42)),
        ]),
        'KNN': Pipeline([
            ('scaler', StandardScaler()),
            ('clf',    KNeighborsClassifier(n_neighbors=7,
                                            metric='euclidean',
                                            weights='distance')),
        ]),
        'Gradient Boosting': Pipeline([
            ('scaler', StandardScaler()),
            ('clf',    GradientBoostingClassifier(
                            n_estimators=150,
                            learning_rate=0.1,
                            max_depth=4,
                            random_state=42)),
        ]),
    }


# ── Training & evaluation ─────────────────────────────────────────────────────

class TempoClassifier:
    """
    Wraps training, evaluation, prediction, and persistence.

    Usage
    -----
    >>> clf = TempoClassifier()
    >>> results = clf.train(X_train, y_train)
    >>> pred = clf.predict(X_test)
    >>> clf.save()
    """

    def __init__(self):
        self.best_pipeline: Pipeline | None = None
        self.best_name:     str             = ''
        self.label_encoder: LabelEncoder    = LabelEncoder()
        self.label_encoder.fit(LABEL_ORDER)
        self.feature_importances_: np.ndarray | None = None

    # ── Training ──────────────────────────────────────────────────────────

    def train(self,
              X: np.ndarray,
              y: list[str],
              cv_folds: int = 5) -> dict:
        """
        Benchmark all classifiers with stratified K-fold CV and select the best.

        Parameters
        ----------
        X        : Feature matrix (n_samples, n_features)
        y        : List of string labels  ('slow'/'medium'/'fast')
        cv_folds : Number of cross-validation folds

        Returns
        -------
        results : dict with CV scores, best model name, and best accuracy
        """
        y_enc   = self.label_encoder.transform(y)
        cv      = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        clfs    = _build_classifiers()
        results = {}

        print("\n" + "="*60)
        print("  Classifier Benchmark  (Stratified {}-fold CV)".format(cv_folds))
        print("="*60)

        best_score = -1.0
        best_name  = ''
        best_pipe  = None

        for name, pipe in clfs.items():
            scores = cross_val_score(pipe, X, y_enc, cv=cv,
                                     scoring='accuracy', n_jobs=-1)
            mean_acc = scores.mean()
            std_acc  = scores.std()
            results[name] = {'cv_mean': mean_acc, 'cv_std': std_acc,
                             'cv_scores': scores.tolist()}
            status = " ★ BEST" if mean_acc > best_score else ""
            print(f"  {name:<22s}  acc = {mean_acc:.4f} ± {std_acc:.4f}{status}")
            if mean_acc > best_score:
                best_score = mean_acc
                best_name  = name
                best_pipe  = pipe

        print("="*60)
        print(f"\n  Selected: {best_name}  (CV acc = {best_score:.4f})\n")

        # Final fit on full training data
        best_pipe.fit(X, y_enc)
        self.best_pipeline = best_pipe
        self.best_name     = best_name

        # Feature importances (only available for tree-based models)
        clf_step = best_pipe.named_steps['clf']
        if hasattr(clf_step, 'feature_importances_'):
            self.feature_importances_ = clf_step.feature_importances_

        results['best_model']     = best_name
        results['best_cv_score']  = best_score
        return results

    # ── Evaluation ────────────────────────────────────────────────────────

    def evaluate(self, X_test: np.ndarray, y_test: list[str]) -> dict:
        """
        Evaluate the trained model on a hold-out test set.

        Returns
        -------
        dict with accuracy, confusion_matrix, classification_report
        """
        if self.best_pipeline is None:
            raise RuntimeError("Call train() before evaluate().")

        y_enc   = self.label_encoder.transform(y_test)
        y_pred  = self.best_pipeline.predict(X_test)

        acc     = accuracy_score(y_enc, y_pred)
        cm      = confusion_matrix(y_enc, y_pred)
        report  = classification_report(
                      y_enc, y_pred,
                      target_names=self.label_encoder.classes_,
                      output_dict=True)

        print("\n── Test-set Evaluation ─────────────────────────────")
        print(f"  Accuracy : {acc:.4f}")
        print("\n  Confusion Matrix:")
        labels = self.label_encoder.classes_
        header = "        " + "  ".join(f"{l:>7s}" for l in labels)
        print(header)
        for i, row in enumerate(cm):
            print(f"  {labels[i]:6s}" + "  ".join(f"{v:7d}" for v in row))
        print("\n  Classification Report:")
        print(classification_report(y_enc, y_pred,
                                    target_names=self.label_encoder.classes_))

        return {'accuracy': acc, 'confusion_matrix': cm.tolist(),
                'report': report}

    # ── Prediction ────────────────────────────────────────────────────────

    def predict(self, X: np.ndarray) -> list[str]:
        """Predict tempo class(es) for one or more feature vectors."""
        if self.best_pipeline is None:
            raise RuntimeError("Call train() or load() before predict().")
        y_enc = self.best_pipeline.predict(X)
        return self.label_encoder.inverse_transform(y_enc).tolist()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probability matrix (n_samples, 3)."""
        if self.best_pipeline is None:
            raise RuntimeError("Call train() or load() before predict_proba().")
        clf = self.best_pipeline.named_steps['clf']
        if hasattr(clf, 'predict_proba'):
            X_scaled = self.best_pipeline.named_steps['scaler'].transform(X)
            return clf.predict_proba(X_scaled)
        raise ValueError(f"Classifier '{self.best_name}' does not support probabilities.")

    def predict_single(self, x: np.ndarray) -> tuple[str, dict]:
        """
        Predict a single sample.

        Parameters
        ----------
        x : Feature vector, shape (n_features,)

        Returns
        -------
        (label, probabilities_dict)
        """
        X_2d    = x.reshape(1, -1)
        label   = self.predict(X_2d)[0]
        try:
            probs   = self.predict_proba(X_2d)[0]   # (3,)
            prob_dict = {cls: float(p)
                         for cls, p in zip(self.label_encoder.classes_, probs)}
        except Exception:
            prob_dict = {label: 1.0}
        return label, prob_dict

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, path: str = MODEL_PATH) -> None:
        """Serialise the trained model to disk using joblib."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            'pipeline':      self.best_pipeline,
            'label_encoder': self.label_encoder,
            'best_name':     self.best_name,
            'feature_importances': self.feature_importances_,
        }
        joblib.dump(payload, path)
        print(f"  💾  Model saved → {path}")

    def load(self, path: str = MODEL_PATH) -> None:
        """Load a previously trained model from disk."""
        payload                  = joblib.load(path)
        self.best_pipeline       = payload['pipeline']
        self.label_encoder       = payload['label_encoder']
        self.best_name           = payload['best_name']
        self.feature_importances_ = payload.get('feature_importances')
        print(f"  ✅  Model loaded ← {path}  [{self.best_name}]")
