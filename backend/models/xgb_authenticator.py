import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.ensemble import RandomForestClassifier

from backend.config import MODELS_DIR
from backend.feature_extraction import FEATURE_NAMES

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    xgb = None
    XGB_AVAILABLE = False

MODEL_PATH = MODELS_DIR / "xgb_model.joblib"
SCALER_PATH = MODELS_DIR / "scaler.joblib"
ENCODER_PATH = MODELS_DIR / "label_encoder.joblib"
METRICS_PATH = MODELS_DIR / "training_metrics.json"

class XGBKeystrokeAuthenticator:
    """
    Phase 3: Machine Learning Model (XGBoost)
    Implements Gradient Boosted Decision Trees for multi-user identification
    and authentic user verification.
    """

    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = FEATURE_NAMES
        self.model_type = "XGBoost Classifier" if XGB_AVAILABLE else "Random Forest Classifier"
        self.metrics: Dict[str, Any] = {}
        self.load_if_exists()

    def train(self, df_x: pd.DataFrame, sr_y: pd.Series) -> Dict[str, Any]:
        """
        Trains the XGBoost model on keystroke and behavioral features.
        Calculates accuracy, feature importances, and classification report.
        """
        X = df_x[self.feature_names].values
        y_raw = sr_y.values

        # Encode user string labels into numerical indices
        y = self.label_encoder.fit_transform(y_raw)

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Stratified train/test split (80/20)
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y
        )

        if XGB_AVAILABLE and xgb is not None:
            self.model_type = "XGBoost Classifier (Gradient Boosted Trees)"
            self.model = xgb.XGBClassifier(
                n_estimators=120,
                max_depth=5,
                learning_rate=0.08,
                subsample=0.85,
                colsample_bytree=0.85,
                eval_metric="mlogloss",
                random_state=42
            )
        else:
            self.model_type = "Random Forest Classifier (Ensemble Fallback)"
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=12,
                random_state=42
            )

        self.model.fit(X_train, y_train)

        # Evaluation
        y_pred = self.model.predict(X_test)
        acc = float(accuracy_score(y_test, y_pred))
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted", zero_division=0)

        # Feature Importances
        if hasattr(self.model, "feature_importances_"):
            raw_imp = self.model.feature_importances_
            feature_importance = [
                {"feature": feat, "importance": round(float(imp), 4)}
                for feat, imp in zip(self.feature_names, raw_imp)
            ]
            feature_importance.sort(key=lambda x: x["importance"], reverse=True)
        else:
            feature_importance = [{"feature": f, "importance": 0.0} for f in self.feature_names]

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred).tolist()

        import datetime
        self.metrics = {
            "model_type": self.model_type,
            "accuracy": round(acc, 4),
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1_score": round(float(f1), 4),
            "num_classes": len(self.label_encoder.classes_),
            "classes": [str(c) for c in self.label_encoder.classes_],
            "feature_importance": feature_importance,
            "confusion_matrix": cm,
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "total_samples": len(X_train) + len(X_test),
            "last_trained_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

        # Save artifacts
        self.save()
        return self.metrics

    def predict_user(self, feature_vector: list) -> Dict[str, Any]:
        """
        Predicts most likely user and probability distribution across enrolled profiles.
        """
        if self.model is None:
            return {"status": "error", "message": "Model not trained yet"}

        X = np.array(feature_vector).reshape(1, -1)
        X_scaled = self.scaler.transform(X)

        pred_idx = self.model.predict(X_scaled)[0]
        predicted_user = self.label_encoder.inverse_transform([pred_idx])[0]

        probabilities = {}
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(X_scaled)[0]
            for cls_name, prob in zip(self.label_encoder.classes_, probs):
                probabilities[str(cls_name)] = round(float(prob), 4)

        top_prob = probabilities.get(str(predicted_user), 1.0)

        return {
            "predicted_user": str(predicted_user),
            "confidence": round(float(top_prob), 4),
            "probabilities": probabilities
        }

    def verify_claimed_user(self, claimed_user: str, feature_vector: list) -> Dict[str, Any]:
        """
        Verifies if the biometric vector matches the specific claimed user.
        """
        prediction = self.predict_user(feature_vector)
        if "error" in prediction.get("status", ""):
            return prediction

        probs = prediction.get("probabilities", {})
        claimed_prob = probs.get(claimed_user, 0.0)
        is_match = (prediction.get("predicted_user") == claimed_user)

        return {
            "claimed_user": claimed_user,
            "predicted_user": prediction.get("predicted_user"),
            "is_identity_match": is_match,
            "claimed_user_probability": round(float(claimed_prob), 4),
            "confidence": prediction.get("confidence", 0.0)
        }

    def save(self):
        joblib.dump(self.model, MODEL_PATH)
        joblib.dump(self.scaler, SCALER_PATH)
        joblib.dump(self.label_encoder, ENCODER_PATH)
        import json
        with open(METRICS_PATH, "w") as f:
            json.dump(self.metrics, f, indent=2)

    def load_if_exists(self) -> bool:
        if MODEL_PATH.exists() and SCALER_PATH.exists() and ENCODER_PATH.exists():
            try:
                self.model = joblib.load(MODEL_PATH)
                self.scaler = joblib.load(SCALER_PATH)
                self.label_encoder = joblib.load(ENCODER_PATH)
                if METRICS_PATH.exists():
                    import json
                    with open(METRICS_PATH, "r") as f:
                        self.metrics = json.load(f)
                return True
            except Exception as e:
                print(f"Failed to load model: {e}")
        return False
