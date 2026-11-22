"""
Siamese Multi-Layer Perceptron (MLP) for Keystroke Dynamics Biometric Verification
================================================================================
Implements a deep metric learning architecture using twin sub-networks with shared weights.
Consumes 14-dimensional behavioral keystroke feature vectors, projects them into a
learned 16-dimensional metric embedding space on a unit hypersphere, and computes
genuine vs. impostor similarity using contrastive pairwise loss.

Preserves complete independence from the XGBoost classifier and classical anomaly detector.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import joblib

logger = logging.getLogger(__name__)

# Check PyTorch availability
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    nn = object

from backend.config import (
    SIAMESE_MODEL_PATH,
    SIAMESE_SCALER_PATH,
    SIAMESE_CONFIG_PATH,
    SIAMESE_METRICS_PATH,
)
from backend.feature_extraction import FEATURE_NAMES


if TORCH_AVAILABLE:
    class EmbeddingNetwork(nn.Module):
        """
        Sub-network (embedding tower) for the Siamese architecture.
        Transforms a 14-dimensional keystroke feature vector into a compact,
        L2-normalized embedding representation.
        """
        def __init__(self, input_dim: int = 14, embedding_dim: int = 16, dropout_rate: float = 0.2):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(64, 32),
                nn.BatchNorm1d(32),
                nn.ReLU(),
                nn.Dropout(dropout_rate * 0.5),
                nn.Linear(32, embedding_dim)
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            raw_emb = self.net(x)
            # L2 normalization projects embeddings onto unit hypersphere (||e||_2 = 1)
            norm_emb = F.normalize(raw_emb, p=2, dim=-1)
            return norm_emb


    class SiameseNetwork(nn.Module):
        """
        Siamese Network with shared weights across twin branches.
        Accepts pairs of feature vectors (probe and gallery reference).
        """
        def __init__(self, input_dim: int = 14, embedding_dim: int = 16, dropout_rate: float = 0.2):
            super().__init__()
            self.embedding_net = EmbeddingNetwork(
                input_dim=input_dim,
                embedding_dim=embedding_dim,
                dropout_rate=dropout_rate
            )

        def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            e1 = self.embedding_net(x1)
            e2 = self.embedding_net(x2)
            return e1, e2

        def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
            return self.embedding_net(x)


    class ContrastiveLoss(nn.Module):
        """
        Contrastive Loss for Siamese metric learning:
        L(y, d) = 0.5 * y * d^2 + 0.5 * (1 - y) * max(0, margin - d)^2
        where y = 1 for genuine pairs (same user) and y = 0 for impostor pairs.
        """
        def __init__(self, margin: float = 1.0):
            super().__init__()
            self.margin = margin

        def forward(self, e1: torch.Tensor, e2: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            # Euclidean distance between unit vectors: d in [0, 2]
            euclidean_distance = F.pairwise_distance(e1, e2, keepdim=True)
            loss_contrastive = torch.mean(
                0.5 * target * torch.pow(euclidean_distance, 2) +
                0.5 * (1.0 - target) * torch.pow(torch.clamp(self.margin - euclidean_distance, min=0.0), 2)
            )
            return loss_contrastive


class SiameseMLPAuthenticator:
    """
    Inference and lifecycle manager for the Siamese MLP behavioral biometric model.
    Provides similarity scoring against enrolled biometric templates.
    """

    def __init__(
        self,
        model_path: Path = SIAMESE_MODEL_PATH,
        scaler_path: Path = SIAMESE_SCALER_PATH,
        config_path: Path = SIAMESE_CONFIG_PATH,
        metrics_path: Path = SIAMESE_METRICS_PATH,
    ):
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.config_path = config_path
        self.metrics_path = metrics_path

        self.model: Optional[Any] = None
        self.scaler: Optional[Any] = None
        self.config: Dict[str, Any] = {
            "input_dim": len(FEATURE_NAMES),
            "embedding_dim": 16,
            "dropout_rate": 0.2,
            "decision_threshold_similarity": 0.9888,
            "gallery_aggregation": "median",
            "shadow_mode": True,
            "margin": 1.0
        }
        self.metrics: Dict[str, Any] = {}
        self.device = "cpu"
        self.is_loaded = False

        if TORCH_AVAILABLE:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.load_if_exists()

    def load_if_exists(self) -> bool:
        """
        Safely attempts to load model weights, scaler, and config.
        Returns True if all required artifacts loaded successfully, False otherwise.
        Never raises exceptions that would break caller startup.
        """
        if not TORCH_AVAILABLE:
            logger.warning("PyTorch not installed. Siamese MLP is disabled.")
            return False

        if not (self.model_path.exists() and self.scaler_path.exists()):
            self.is_loaded = False
            return False

        try:
            # Load config
            if self.config_path.exists():
                with open(self.config_path, "r", encoding="utf-8") as f:
                    self.config.update(json.load(f))

            # Load metrics
            if self.metrics_path.exists():
                with open(self.metrics_path, "r", encoding="utf-8") as f:
                    self.metrics = json.load(f)

            # Load scaler
            self.scaler = joblib.load(self.scaler_path)

            # Instantiate and load model
            model = SiameseNetwork(
                input_dim=self.config.get("input_dim", len(FEATURE_NAMES)),
                embedding_dim=self.config.get("embedding_dim", 16),
                dropout_rate=self.config.get("dropout_rate", 0.2)
            )
            state_dict = torch.load(self.model_path, map_location=self.device, weights_only=False)
            model.load_state_dict(state_dict)

            model.to(self.device)
            model.eval()

            self.model = model
            self.is_loaded = True
            logger.info("Siamese MLP biometric authenticator successfully loaded.")
            return True
        except Exception as e:
            logger.warning("Failed to load Siamese MLP model artifacts: %s", e)
            self.model = None
            self.scaler = None
            self.is_loaded = False
            return False

    def compute_embedding(self, feature_vector: List[float]) -> Optional[np.ndarray]:
        """
        Normalizes a single 14-dimensional feature vector and produces its 16-d unit embedding.
        """
        if not self.is_loaded or self.model is None or self.scaler is None or not TORCH_AVAILABLE:
            return None

        if len(feature_vector) != len(FEATURE_NAMES):
            return None

        try:
            arr = np.array(feature_vector, dtype=np.float32).reshape(1, -1)
            arr_scaled = self.scaler.transform(arr)
            tensor_x = torch.from_numpy(arr_scaled).float().to(self.device)

            with torch.no_grad():
                emb = self.model.get_embedding(tensor_x)
                emb_np = emb.cpu().numpy()[0]
            return emb_np
        except Exception as e:
            logger.warning("Error computing Siamese embedding: %s", e)
            return None

    def compute_pairwise_similarity(
        self, vec_a: List[float], vec_b: List[float]
    ) -> Dict[str, Any]:
        """
        Calculates similarity and distance between two individual keystroke feature vectors.
        Returns:
            - distance: Euclidean distance on unit sphere in [0, 2]
            - cosine_similarity: Dot product in [-1, 1]
            - similarity_score: Scaled metric in [0, 1] (1.0 = identical cadence)
            - is_match: True if similarity_score >= decision_threshold
        """
        if not self.is_loaded:
            return {
                "available": False,
                "reason": "Model artifacts not loaded",
                "similarity_score": None
            }

        emb_a = self.compute_embedding(vec_a)
        emb_b = self.compute_embedding(vec_b)

        if emb_a is None or emb_b is None:
            return {
                "available": False,
                "reason": "Invalid feature dimensions or computation failure",
                "similarity_score": None
            }

        # Distance on unit sphere
        dist = float(np.linalg.norm(emb_a - emb_b))
        # Cosine similarity for unit vectors: e_a . e_b = 1 - 0.5 * dist^2
        cos_sim = float(np.dot(emb_a, emb_b))
        cos_sim = max(-1.0, min(1.0, cos_sim))

        # Map cosine similarity [-1, 1] linearly to [0, 1]
        similarity_score = round(float((cos_sim + 1.0) / 2.0), 4)

        threshold = self.config.get("decision_threshold_similarity", 0.65)
        is_match = similarity_score >= threshold

        return {
            "available": True,
            "euclidean_distance": round(dist, 4),
            "cosine_similarity": round(cos_sim, 4),
            "similarity_score": similarity_score,
            "is_match": is_match,
            "threshold": threshold
        }

    def verify_against_gallery(
        self,
        probe_vec: List[float],
        gallery_vectors: List[List[float]],
        aggregation_method: Optional[str] = None,
        threshold: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Compares an incoming probe vector against multiple enrolled gallery vectors
        belonging to a claimed user.

        Phase 2 Updates:
        - Default aggregation is 'median', which protects against extreme-value FAR inflation.
        - Correctly handles single-sample galleries (N=1), even N, and odd N.
        - Forbids maximum similarity from ever serving as the authentication decision score.
        - Aggregation method is configurable ('median', 'mean', 'top2_mean', 'composite_0.7_0.3').
        - Evaluates in non-blocking shadow mode at frozen operating threshold (default: 0.9888).
        """
        default_thresh = float(self.config.get("decision_threshold_similarity", 0.9888))
        eval_thresh = float(threshold if threshold is not None else default_thresh)

        if not self.is_loaded:
            return {
                "available": False,
                "reason": "Siamese MLP model not loaded",
                "similarity_score": None,
                "anomaly_score_equiv": None,
                "is_match": False,
                "threshold": eval_thresh,
                "shadow_mode": True
            }

        if not gallery_vectors or len(gallery_vectors) < 1:
            return {
                "available": False,
                "reason": "No enrolled gallery templates available for comparison",
                "similarity_score": None,
                "anomaly_score_equiv": None,
                "is_match": False,
                "threshold": eval_thresh,
                "shadow_mode": True
            }

        probe_emb = self.compute_embedding(probe_vec)
        if probe_emb is None:
            return {
                "available": False,
                "reason": "Probe feature extraction/embedding failure",
                "similarity_score": None,
                "anomaly_score_equiv": None,
                "is_match": False,
                "threshold": eval_thresh,
                "shadow_mode": True
            }

        similarities: List[float] = []
        distances: List[float] = []

        for g_vec in gallery_vectors:
            g_emb = self.compute_embedding(g_vec)
            if g_emb is not None:
                d = float(np.linalg.norm(probe_emb - g_emb))
                cos = float(np.dot(probe_emb, g_emb))
                cos = max(-1.0, min(1.0, cos))
                sim = float((cos + 1.0) / 2.0)
                similarities.append(sim)
                distances.append(d)

        if not similarities:
            return {
                "available": False,
                "reason": "Could not compute gallery embeddings",
                "similarity_score": None,
                "anomaly_score_equiv": None,
                "is_match": False,
                "threshold": eval_thresh,
                "shadow_mode": True
            }

        sim_arr = np.array(similarities, dtype=np.float64)
        mean_sim = float(np.mean(sim_arr))
        max_sim = float(np.max(sim_arr))
        min_sim = float(np.min(sim_arr))
        median_sim = float(np.median(sim_arr))
        min_dist = float(np.min(distances))
        mean_dist = float(np.mean(distances))

        # Configurable aggregation method resolution
        req_method = (aggregation_method or self.config.get("gallery_aggregation", "median")).lower().strip()

        # Strict Security Constraint: NEVER allow maximum similarity as the decision score
        if req_method in ["max", "maximum"]:
            logger.warning(
                "Maximum similarity is forbidden as an authentication decision score due to severe "
                "extreme-value FAR inflation (31.33%% at K=10). Automatically falling back to median similarity."
            )
            req_method = "median"

        if req_method == "median":
            # Handled correctly for:
            # - N = 1: exactly the single element
            # - Odd N: exact central ordered element
            # - Even N: arithmetic mean of the two central ordered elements
            effective_sim = median_sim
        elif req_method == "mean":
            effective_sim = mean_sim
        elif req_method in ["top2_mean", "top_k_mean"]:
            sorted_sims = sorted(similarities, reverse=True)
            k_top = min(2, len(sorted_sims))
            effective_sim = float(np.mean(sorted_sims[:k_top]))
        elif req_method == "composite_0.7_0.3":
            effective_sim = float(0.7 * mean_sim + 0.3 * max_sim)
        else:
            logger.warning("Unrecognized gallery aggregation '%s'; falling back to 'median'.", req_method)
            effective_sim = median_sim
            req_method = "median"

        effective_sim = round(float(effective_sim), 4)
        is_match = bool(effective_sim >= eval_thresh)

        # Anomaly score equivalent in [0, 1] where 0.0 is perfect genuine match, 1.0 is impostor
        anomaly_equiv = round(float(max(0.0, min(1.0, 1.0 - effective_sim))), 4)

        return {
            "available": True,
            "similarity_score": effective_sim,
            "anomaly_score_equiv": anomaly_equiv,
            "aggregation_method": req_method,
            "median_similarity": round(median_sim, 4),
            "mean_similarity": round(mean_sim, 4),
            "max_similarity": round(max_sim, 4),
            "min_similarity": round(min_sim, 4),
            "min_distance": round(min_dist, 4),
            "mean_distance": round(mean_dist, 4),
            "is_match": is_match,
            "threshold": eval_thresh,
            "gallery_size": len(similarities),
            "shadow_mode": True
        }
