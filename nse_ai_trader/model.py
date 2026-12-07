"""The 'AI' part: estimates P(stock closes > open + 0.2% | it gapped up).

Structure follows Bardol's meta-strategy idea: a simple rule (gap-up) proposes the trade, and a learned
model predicts whether *that trade* will pay, so only promising trades are sent.

Problem statement / target (QuantInsti ch.2): "Given today's gap-up, will the stock still be higher at the
close than where it opened?"  y = 1 if Close/Open - 1 > label_thr.
Features: stationary (returns, ratios, ranks - no raw prices), pruned for correlation with Spearman rank
correlation (Bardol ch.3: Pearson misses non-linear links). Splits are chronological, never shuffled.

Model competition (Bardol ch.3, "ensemble of competitive models"): gradient boosting, random forest and
logistic regression are each trained on the earlier 80% of days and scored (AUC) on the later 20%. Models
that beat chance are refit on everything and soft-vote (average probabilities). No purging/embargo is needed
because each label is a same-day open->close return: label windows never overlap across days.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES
from .metrics import classification_stats


def prune_correlated(X: pd.DataFrame, thr: float = 0.9) -> list[str]:
    corr = X.corr(method="spearman").abs()
    keep: list[str] = []
    for c in X.columns:
        if all(corr.loc[c, k] < thr for k in keep):
            keep.append(c)
    return keep


def _candidates() -> dict:
    return {
        "hgb": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                              l2_regularization=1.0, min_samples_leaf=200, random_state=7),
        "rf": RandomForestClassifier(n_estimators=100, max_depth=6, min_samples_leaf=100, n_jobs=-1,
                                     random_state=7),
        "logit": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500)),
    }


class GapModel:
    def __init__(self, gap_min: float = 0.003, label_thr: float = 0.002, corr_thr: float = 0.9):
        self.gap_min, self.label_thr, self.corr_thr = gap_min, label_thr, corr_thr
        self.features: list[str] = list(FEATURES)
        self.models: dict = {}
        self.val_auc: dict[str, float] = {}

    @property
    def is_fitted(self) -> bool:
        return bool(getattr(self, "models", None)) or getattr(self, "clf", None) is not None

    def _xy(self, panel: pd.DataFrame, cols: list[str] | None = None):
        cols = cols or self.features
        d = panel.dropna(subset=cols + ["intraday"])
        d = d[d["gap"] >= self.gap_min]
        return d[cols], (d["intraday"] > self.label_thr).astype(int)

    def fit(self, panel: pd.DataFrame) -> "GapModel":
        X, y = self._xy(panel, list(FEATURES))
        if len(X) < 500 or y.nunique() < 2:
            raise ValueError(f"Not enough gap-up training rows ({len(X)}) to fit a model.")
        self.features = prune_correlated(X, self.corr_thr)
        Xf = X[self.features]

        dates = panel.loc[X.index, "date"]
        ud = np.sort(dates.unique())
        cut = ud[int(len(ud) * 0.8)]
        tr = (dates < cut).to_numpy()
        self.val_auc = {}
        keep = ["hgb"]
        if tr.sum() >= 300 and (~tr).sum() >= 100 and y[tr].nunique() == 2 and y[~tr].nunique() == 2:
            for name, clf in _candidates().items():
                clf.fit(Xf[tr], y[tr])
                self.val_auc[name] = float(roc_auc_score(y[~tr], clf.predict_proba(Xf[~tr])[:, 1]))
            keep = [n for n, a in self.val_auc.items() if a > 0.5] or [max(self.val_auc, key=self.val_auc.get)]
        self.models = {}
        for name in keep:
            clf = _candidates()[name]
            clf.fit(Xf, y)
            self.models[name] = clf
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        models = getattr(self, "models", None) or ({"hgb": self.clf} if getattr(self, "clf", None) else {})
        if not models:
            raise RuntimeError("Model not trained")
        return np.mean([m.predict_proba(X[self.features])[:, 1] for m in models.values()], axis=0)

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "GapModel | None":
        p = Path(path)
        return joblib.load(p) if p.exists() else None

    def evaluate(self, panel: pd.DataFrame, test_frac: float = 0.2, top_n: int = 20,
                 threshold: float = 0.52) -> dict:
        """Chronological hold-out: AUC, per-class classifier stats (accuracy alone misleads) and the average
        open->close return of the top-N by probability vs all gap-ups."""
        dates = np.sort(panel["date"].unique())
        cut = dates[int(len(dates) * (1 - test_frac))]
        train, test = panel[panel["date"] < cut], panel[panel["date"] >= cut]
        m = GapModel(self.gap_min, self.label_thr, self.corr_thr).fit(train)
        X, y = m._xy(test)
        d = test.loc[X.index].copy()
        d["prob"] = m.predict(X)
        top = d.sort_values("prob", ascending=False).groupby("date").head(top_n)
        out = {"test_start": str(pd.Timestamp(cut).date()), "rows": len(d), "features_kept": m.features,
               "models_used": list(m.models), "validation_auc_by_model": m.val_auc,
               "auc": float(roc_auc_score(y, d["prob"])) if y.nunique() > 1 else float("nan"),
               "base_rate": float(y.mean()),
               "avg_ret_all_gapups_%": float(d["intraday"].mean() * 100),
               "avg_ret_top_by_prob_%": float(top["intraday"].mean() * 100)}
        out.update(classification_stats(y, (d["prob"] >= threshold).astype(int)))
        return out
