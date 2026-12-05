"""
Phase F-1: Experimental Face Verification Module
Backend Model Loader, Image Preprocessing, and Embedding Extraction Engine.

Architecture:
  - Deep Metric Learning using InceptionResnetV1 architecture (512-dimensional L2-normalized embeddings).
  - CPU-compatible inference with thread-safe lazy model loading.
  - Safe Pretrained Checkpoint Loading: Uses authentic VGGFace2 weights verified by SHA-256 checksum.
  - Fail-Closed Policy: Explicitly refuses to extract identity embeddings or enroll templates
    if pretrained weights are missing, corrupt, or unverified. Never silently falls back to random weights.
  - Zero-Image Retention: Images are processed exclusively in RAM and immediately released.
  - Strict input validation, numerical bounding, and mathematical stability.
  - Research isolation: Modality operates with zero live authentication decision authority.
"""

import io
import json
import math
import base64
import hashlib
import logging
from datetime import datetime
from pathlib import Path
from typing import Union, List, Dict, Any, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from backend.config import BASE_DIR, MODELS_DIR
from backend.database import get_connection

logger = logging.getLogger("face_verifier")

# Model configuration constants
EMBEDDING_DIM = 512
TARGET_IMAGE_SIZE = (160, 160)

# Checkpoint paths and cryptographic identity
WEIGHTS_FILENAME = "vggface2_incept_resnet_v1.pt"
DEFAULT_WEIGHTS_PATH = MODELS_DIR / WEIGHTS_FILENAME
EXPECTED_VGGFACE2_SHA256 = "281cebca8662831adb987a874bdcb36e73f5b1c6dc5ee5878f305e985625d99b"

# Model status identifiers
MODEL_VERSION_PRETRAINED = "InceptionResnetV1-VGGFace2"
MODEL_VERSION_UNTRAINED = "InceptionResnetV1-UNTRAINED"

# Research hypothesis threshold (provisional only; NOT a calibrated production security threshold)
PROVISIONAL_RESEARCH_THRESHOLD = 0.72


def compute_file_sha256(filepath: Union[str, Path]) -> str:
    """Computes the SHA-256 cryptographic hash of a local file in 1MB chunks."""
    p = Path(filepath)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {p}")
    sha = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1024 * 1024):
            sha.update(chunk)
    return sha.hexdigest()


# ============================================================================
# 1. InceptionResnetV1 PyTorch Architecture Definition
# ============================================================================

class BasicConv2d(nn.Module):
    def __init__(self, in_planes: int, out_planes: int, kernel_size: Union[int, Tuple[int, int]], stride: int, padding: int = 0):
        super().__init__()
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_planes, eps=0.001, momentum=0.1, affine=True)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class Block35(nn.Module):
    def __init__(self, scale: float = 1.0):
        super().__init__()
        self.scale = scale
        self.branch0 = BasicConv2d(256, 32, kernel_size=1, stride=1)
        self.branch1 = nn.Sequential(
            BasicConv2d(256, 32, kernel_size=1, stride=1),
            BasicConv2d(32, 32, kernel_size=3, stride=1, padding=1)
        )
        self.branch2 = nn.Sequential(
            BasicConv2d(256, 32, kernel_size=1, stride=1),
            BasicConv2d(32, 32, kernel_size=3, stride=1, padding=1),
            BasicConv2d(32, 32, kernel_size=3, stride=1, padding=1)
        )
        self.conv2d = nn.Conv2d(96, 256, kernel_size=1, stride=1)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        out = torch.cat((x0, x1, x2), 1)
        out = self.conv2d(out)
        out = out * self.scale + x
        out = self.relu(out)
        return out


class Block17(nn.Module):
    def __init__(self, scale: float = 1.0):
        super().__init__()
        self.scale = scale
        self.branch0 = BasicConv2d(896, 128, kernel_size=1, stride=1)
        self.branch1 = nn.Sequential(
            BasicConv2d(896, 128, kernel_size=1, stride=1),
            BasicConv2d(128, 128, kernel_size=(1, 7), stride=1, padding=(0, 3)),
            BasicConv2d(128, 128, kernel_size=(7, 1), stride=1, padding=(3, 0))
        )
        self.conv2d = nn.Conv2d(256, 896, kernel_size=1, stride=1)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        out = torch.cat((x0, x1), 1)
        out = self.conv2d(out)
        out = out * self.scale + x
        out = self.relu(out)
        return out


class Block8(nn.Module):
    def __init__(self, scale: float = 1.0, no_relu: bool = False):
        super().__init__()
        self.scale = scale
        self.no_relu = no_relu
        self.branch0 = BasicConv2d(1792, 192, kernel_size=1, stride=1)
        self.branch1 = nn.Sequential(
            BasicConv2d(1792, 192, kernel_size=1, stride=1),
            BasicConv2d(192, 192, kernel_size=(1, 3), stride=1, padding=(0, 1)),
            BasicConv2d(192, 192, kernel_size=(3, 1), stride=1, padding=(1, 0))
        )
        self.conv2d = nn.Conv2d(384, 1792, kernel_size=1, stride=1)
        if not self.no_relu:
            self.relu = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        out = torch.cat((x0, x1), 1)
        out = self.conv2d(out)
        out = out * self.scale + x
        if not self.no_relu:
            out = self.relu(out)
        return out


class Mixed_6a(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch0 = BasicConv2d(256, 384, kernel_size=3, stride=2)
        self.branch1 = nn.Sequential(
            BasicConv2d(256, 192, kernel_size=1, stride=1),
            BasicConv2d(192, 192, kernel_size=3, stride=1, padding=1),
            BasicConv2d(192, 256, kernel_size=3, stride=2)
        )
        self.branch2 = nn.MaxPool2d(3, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        out = torch.cat((x0, x1, x2), 1)
        return out


class Mixed_7a(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch0 = nn.Sequential(
            BasicConv2d(896, 256, kernel_size=1, stride=1),
            BasicConv2d(256, 384, kernel_size=3, stride=2)
        )
        self.branch1 = nn.Sequential(
            BasicConv2d(896, 256, kernel_size=1, stride=1),
            BasicConv2d(256, 256, kernel_size=3, stride=2)
        )
        self.branch2 = nn.Sequential(
            BasicConv2d(896, 256, kernel_size=1, stride=1),
            BasicConv2d(256, 256, kernel_size=3, stride=1, padding=1),
            BasicConv2d(256, 256, kernel_size=3, stride=2)
        )
        self.branch3 = nn.MaxPool2d(3, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        out = torch.cat((x0, x1, x2, x3), 1)
        return out


class InceptionResnetV1(nn.Module):
    """
    Standard Inception-ResNet-v1 architecture for FaceNet / VGGFace2.
    Produces a 512-dimensional output embedding.
    """
    def __init__(self, device: Optional[torch.device] = None):
        super().__init__()
        self.conv2d_1a = BasicConv2d(3, 32, kernel_size=3, stride=2)
        self.conv2d_2a = BasicConv2d(32, 32, kernel_size=3, stride=1)
        self.conv2d_2b = BasicConv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.maxpool_3a = nn.MaxPool2d(3, stride=2)
        self.conv2d_3b = BasicConv2d(64, 80, kernel_size=1, stride=1)
        self.conv2d_4a = BasicConv2d(80, 192, kernel_size=3, stride=1)
        self.conv2d_4b = BasicConv2d(192, 256, kernel_size=3, stride=2)
        
        self.repeat_1 = nn.Sequential(
            Block35(scale=0.17),
            Block35(scale=0.17),
            Block35(scale=0.17),
            Block35(scale=0.17),
            Block35(scale=0.17)
        )
        self.mixed_6a = Mixed_6a()
        self.repeat_2 = nn.Sequential(
            Block17(scale=0.10),
            Block17(scale=0.10),
            Block17(scale=0.10),
            Block17(scale=0.10),
            Block17(scale=0.10),
            Block17(scale=0.10),
            Block17(scale=0.10),
            Block17(scale=0.10),
            Block17(scale=0.10),
            Block17(scale=0.10)
        )
        self.mixed_7a = Mixed_7a()
        self.repeat_3 = nn.Sequential(
            Block8(scale=0.20),
            Block8(scale=0.20),
            Block8(scale=0.20),
            Block8(scale=0.20),
            Block8(scale=0.20)
        )
        self.block8 = Block8(no_relu=True)
        self.avgpool_1a = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.6)
        self.last_linear = nn.Linear(1792, EMBEDDING_DIM, bias=False)
        self.last_bn = nn.BatchNorm1d(EMBEDDING_DIM, eps=0.001, momentum=0.1, affine=True)

        if device:
            self.to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass producing 512-dimensional output embeddings.
        Input shape: (N, 3, 160, 160)
        Output shape: (N, 512)
        """
        x = self.conv2d_1a(x)
        x = self.conv2d_2a(x)
        x = self.conv2d_2b(x)
        x = self.maxpool_3a(x)
        x = self.conv2d_3b(x)
        x = self.conv2d_4a(x)
        x = self.conv2d_4b(x)
        x = self.repeat_1(x)
        x = self.mixed_6a(x)
        x = self.repeat_2(x)
        x = self.mixed_7a(x)
        x = self.repeat_3(x)
        x = self.block8(x)
        x = self.avgpool_1a(x)
        x = self.dropout(x)
        x = self.last_linear(x.reshape(x.shape[0], -1))
        x = self.last_bn(x)
        return x

    def load_pretrained_weights(self, weights_path: Union[str, Path], verify_checksum: bool = True) -> Dict[str, Any]:
        """
        Safely loads pretrained VGGFace2 weights into the architecture.
        Validates checkpoint existence, optional SHA-256 integrity, and strict key compatibility.
        """
        p = Path(weights_path)
        if not p.is_file():
            raise FileNotFoundError(f"Pretrained weights checkpoint not found at: {p}")

        if verify_checksum:
            actual_sha = compute_file_sha256(p)
            if actual_sha != EXPECTED_VGGFACE2_SHA256:
                raise ValueError(
                    f"Checkpoint integrity verification failed for {p}.\n"
                    f"Expected SHA-256: {EXPECTED_VGGFACE2_SHA256}\n"
                    f"Computed SHA-256: {actual_sha}\n"
                    "The checkpoint may be corrupted, incomplete, or tampered with."
                )

        try:
            state_dict = torch.load(p, map_location="cpu")
        except Exception as e:
            raise ValueError(f"Failed to parse PyTorch state dictionary from {p}: {e}")

        if not isinstance(state_dict, dict):
            raise ValueError(f"Expected dict state dictionary in checkpoint, received {type(state_dict).__name__}")

        # The VGGFace2 checkpoint contains classification 'logits.*' keys for the 8631 training identities.
        # We filter them out to strictly match the feature-extraction graph.
        filtered_sd = {k: v for k, v in state_dict.items() if not k.startswith("logits.")}

        try:
            self.load_state_dict(filtered_sd, strict=True)
        except Exception as e:
            raise ValueError(f"State dictionary is incompatible with InceptionResnetV1: {e}")

        self.eval()
        return {
            "status": "loaded",
            "weights_path": str(p),
            "layers_loaded": len(filtered_sd),
            "checksum_verified": verify_checksum
        }


# ============================================================================
# 2. Singleton Lazy Model Manager (Fail-Closed)
# ============================================================================

class FaceEmbeddingModel:
    """
    Manages lazy initialization, caching, checkpoint validation, and CPU lifecycle
    of the InceptionResnetV1 model.

    Fail-Closed Policy:
      - Does NOT instantiate during application import.
      - If pretrained VGGFace2 weights are not found or fail verification,
        the model enters an explicit UNTRAINED state and refuses identity extraction.
      - NEVER silently falls back to random weights.
    """
    _instance: Optional["FaceEmbeddingModel"] = None
    _model: Optional[InceptionResnetV1] = None
    _device: torch.device = torch.device("cpu")
    _is_pretrained: bool = False
    _model_version: str = MODEL_VERSION_UNTRAINED
    _custom_weights_path: Optional[Path] = None

    def __init__(self):
        self._model = None
        self._device = torch.device("cpu")
        self._is_pretrained = False
        self._model_version = MODEL_VERSION_UNTRAINED
        self._custom_weights_path = None

    @classmethod
    def get_instance(cls) -> "FaceEmbeddingModel":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def set_weights_path(self, path: Optional[Union[str, Path]]) -> None:
        """Sets a custom checkpoint path (primarily for testing failure/success cases)."""
        self._custom_weights_path = Path(path) if path is not None else None
        self._model = None
        self._is_pretrained = False
        self._model_version = MODEL_VERSION_UNTRAINED

    def get_model(self) -> InceptionResnetV1:
        """
        Retrieves the cached model or lazily initializes it.
        Attempts to load pretrained weights from the configured path.
        If weights are absent, initializes architecture but marks model as UNTRAINED.
        """
        if self._model is not None:
            return self._model

        model = InceptionResnetV1(device=self._device)
        model.eval()

        target_path = self._custom_weights_path if self._custom_weights_path is not None else DEFAULT_WEIGHTS_PATH

        if target_path.is_file():
            try:
                model.load_pretrained_weights(target_path, verify_checksum=True)
                self._is_pretrained = True
                self._model_version = MODEL_VERSION_PRETRAINED
                logger.info(f"Loaded and verified genuine VGGFace2 weights from {target_path}.")
            except Exception as e:
                self._is_pretrained = False
                self._model_version = MODEL_VERSION_UNTRAINED
                logger.error(f"Failed to load pretrained weights from {target_path}: {e}. Entering UNTRAINED fail-closed state.")
        else:
            self._is_pretrained = False
            self._model_version = MODEL_VERSION_UNTRAINED
            logger.warning(
                f"Pretrained weights not found at {target_path}. "
                "Face recognition engine initialized in UNTRAINED fail-closed mode."
            )

        model.to(self._device)
        model.eval()
        self._model = model
        return self._model

    def set_model(
        self,
        model: nn.Module,
        is_pretrained: bool = True,
        model_version: str = MODEL_VERSION_PRETRAINED
    ) -> None:
        """
        Explicitly inject a model instance (primarily used for unit testing with mocks).
        """
        model.to(self._device)
        model.eval()
        self._model = model
        self._is_pretrained = is_pretrained
        self._model_version = model_version

    def reset_model(self) -> None:
        """Clears the cached model instance and resets readiness states."""
        self._model = None
        self._is_pretrained = False
        self._model_version = MODEL_VERSION_UNTRAINED
        self._custom_weights_path = None

    def is_ready_for_verification(self) -> bool:
        """Returns True only when the model is backed by verified pretrained weights."""
        if self._model is None:
            self.get_model()
        return self._is_pretrained

    def get_model_version(self) -> str:
        """Returns the current model version identifier."""
        if self._model is None:
            self.get_model()
        return self._model_version


# ============================================================================
# 3. Image Input Preprocessing (Zero-Image Retention)
# ============================================================================

def preprocess_face_crop(
    image_input: Union[Image.Image, bytes, str, np.ndarray],
    target_size: Tuple[int, int] = TARGET_IMAGE_SIZE
) -> torch.Tensor:
    """
    Validates, standardizes, and converts an in-memory face crop into a PyTorch tensor.

    Input Formats Supported:
      - PIL.Image.Image instance
      - Raw bytes (JPEG, PNG binary buffer)
      - Base64 string (with or without 'data:image/...;base64,' prefix)
      - Numpy ndarray of shape (H, W, 3) or (H, W)

    Guarantees:
      - Strictly operates in memory. Never writes images to disk.
      - Never logs raw bytes or base64 payloads.
      - Immediately converts to RGB and resizes to target_size (default 160x160).
      - Applies standard FaceNet fixed standardization: (pixel - 127.5) / 128.0
      - Output shape: (1, 3, target_size[0], target_size[1]) float32 tensor.
    """
    if image_input is None:
        raise ValueError("Image input cannot be None.")

    img: Optional[Image.Image] = None

    try:
        if isinstance(image_input, Image.Image):
            img = image_input.copy()
        elif isinstance(image_input, bytes):
            if len(image_input) == 0:
                raise ValueError("Image byte buffer is empty (0 bytes).")
            img = Image.open(io.BytesIO(image_input))
        elif isinstance(image_input, str):
            clean_str = image_input.strip()
            if not clean_str:
                raise ValueError("Image string input is empty.")
            # Check for base64 data URI header
            if "," in clean_str and ("data:image" in clean_str or "base64" in clean_str):
                clean_str = clean_str.split(",", 1)[1]
            try:
                decoded_bytes = base64.b64decode(clean_str)
                if len(decoded_bytes) == 0:
                    raise ValueError("Decoded base64 buffer is empty.")
                img = Image.open(io.BytesIO(decoded_bytes))
            except Exception as b64_err:
                raise ValueError(f"Failed to decode base64 image data: {b64_err}")
        elif isinstance(image_input, np.ndarray):
            if image_input.size == 0:
                raise ValueError("Image numpy array is empty.")
            img = Image.fromarray(image_input)
        else:
            raise TypeError(f"Unsupported image input type: {type(image_input).__name__}")

        # Validate that PIL was able to read image properties
        if img is None:
            raise ValueError("Could not decode image from provided input.")

        # Validate physical dimensions
        w, h = img.size
        if w < 20 or h < 20:
            raise ValueError(f"Image crop dimensions ({w}x{h}) are too small. Minimum required is 20x20 pixels.")

        # Ensure 3-channel RGB format (strips alpha channel, converts grayscale/CMYK)
        if img.mode != "RGB":
            img = img.convert("RGB")

        # Resize to standard model input dimensions using bilinear interpolation
        img_resized = img.resize(target_size, Image.Resampling.BILINEAR)

        # Convert to numpy array float32 and standardize
        np_img = np.asarray(img_resized, dtype=np.float32)
        # FaceNet standardization: (x - 127.5) / 128.0
        standardized = (np_img - 127.5) / 128.0

        # Rearrange dimensions from (H, W, C) to (C, H, W)
        tensor = torch.from_numpy(standardized).permute(2, 0, 1).unsqueeze(0).float()
        return tensor

    except (ValueError, TypeError):
        raise
    except Exception as e:
        raise ValueError(f"Malformed or corrupt image crop: {str(e)}")
    finally:
        # Explicitly release PIL image resources
        if img is not None:
            try:
                img.close()
            except Exception:
                pass


# ============================================================================
# 4. Embedding Utilities & Mathematical Integrity
# ============================================================================

def normalize_l2(vector: Union[List[float], np.ndarray, torch.Tensor]) -> List[float]:
    """
    Normalizes a 512-dimensional vector to unit L2 norm (||v||_2 = 1.0).
    Rejects non-finite values (NaN, Inf) and zero-norm vectors.
    """
    if isinstance(vector, torch.Tensor):
        arr = vector.detach().cpu().numpy().flatten().astype(np.float64)
    elif isinstance(vector, (list, tuple)):
        arr = np.array(vector, dtype=np.float64)
    elif isinstance(vector, np.ndarray):
        arr = vector.flatten().astype(np.float64)
    else:
        raise TypeError(f"Expected list, ndarray, or Tensor; received {type(vector).__name__}")

    if arr.ndim != 1 or len(arr) != EMBEDDING_DIM:
        raise ValueError(f"Expected vector of length {EMBEDDING_DIM}; received length {len(arr)}.")

    if not np.all(np.isfinite(arr)):
        raise ValueError("Vector contains non-finite values (NaN or Inf).")

    norm = np.linalg.norm(arr)
    if norm <= 1e-12:
        raise ValueError("Zero-norm vector cannot be normalized.")

    normalized = arr / norm
    return [round(float(x), 8) for x in normalized]


def validate_embedding(embedding: Any) -> Tuple[bool, str]:
    """
    Validates that an embedding conforms strictly to the expected format:
      - 1D list or array of length 512
      - All elements are finite numbers
      - Non-zero magnitude
      - Norm is reasonably close to 1.0 (unit norm tolerance: [0.95, 1.05])
    """
    if not isinstance(embedding, (list, tuple, np.ndarray, torch.Tensor)):
        return False, f"Embedding must be a list, ndarray, or Tensor; got {type(embedding).__name__}."

    if isinstance(embedding, torch.Tensor):
        arr = embedding.detach().cpu().numpy().flatten()
    elif isinstance(embedding, np.ndarray):
        arr = embedding.flatten()
    else:
        arr = np.array(embedding, dtype=np.float64)

    if arr.ndim != 1 or len(arr) != EMBEDDING_DIM:
        return False, f"Embedding must have length exactly {EMBEDDING_DIM}; received {len(arr)}."

    if not np.all(np.isfinite(arr)):
        return False, "Embedding contains non-finite elements (NaN or Inf)."

    norm = float(np.linalg.norm(arr))
    if norm < 1e-6:
        return False, "Embedding has zero or near-zero norm."

    if abs(norm - 1.0) > 0.05:
        return False, f"Embedding is not unit L2 normalized (||v|| = {norm:.4f})."

    return True, "Valid 512-dimensional embedding."


def calculate_cosine_similarity(emb1: Any, emb2: Any) -> float:
    """
    Calculates cosine similarity between two unit-normalized 512-d embeddings.
    Guarantees numerical stability and bounds the result in [-1.0, 1.0].
    """
    is_valid1, msg1 = validate_embedding(emb1)
    if not is_valid1:
        raise ValueError(f"Embedding 1 is invalid: {msg1}")

    is_valid2, msg2 = validate_embedding(emb2)
    if not is_valid2:
        raise ValueError(f"Embedding 2 is invalid: {msg2}")

    a = np.array(emb1, dtype=np.float64).flatten()
    b = np.array(emb2, dtype=np.float64).flatten()

    dot_product = float(np.dot(a, b))
    # Bound to [-1.0, 1.0] to prevent floating-point rounding epsilon out-of-range
    clamped = max(-1.0, min(1.0, dot_product))
    return round(clamped, 6)


def average_embeddings(embeddings_list: List[Any]) -> List[float]:
    """
    Computes the element-wise average of multiple valid 512-d enrollment embeddings
    and renormalizes the resulting mean vector to unit L2 norm.
    """
    if not isinstance(embeddings_list, list) or len(embeddings_list) < 1:
        raise ValueError("At least 1 valid embedding is required for averaging.")

    valid_vectors = []
    for idx, emb in enumerate(embeddings_list):
        is_valid, msg = validate_embedding(emb)
        if not is_valid:
            raise ValueError(f"Embedding at index {idx} is invalid: {msg}")
        valid_vectors.append(np.array(emb, dtype=np.float64).flatten())

    matrix = np.vstack(valid_vectors)
    mean_vector = np.mean(matrix, axis=0)
    return normalize_l2(mean_vector)


# ============================================================================
# 5. Core Embedding Extraction Engine (Fail-Closed)
# ============================================================================

def extract_face_embedding(
    image_input: Union[Image.Image, bytes, str, np.ndarray],
    model: Optional[nn.Module] = None,
    allow_untrained: bool = False
) -> List[float]:
    """
    Extracts a 512-dimensional, L2-normalized identity embedding from an in-memory face crop.

    Parameters:
      image_input: PIL Image, raw bytes, base64 string, or numpy array.
      model: Optional pre-loaded PyTorch model instance (defaults to FaceEmbeddingModel singleton).
      allow_untrained: If False, enforces fail-closed check that pretrained weights are active.

    Returns:
      List[float] of length 512 with unit norm.

    Raises:
      RuntimeError: If model is not loaded with valid pretrained weights (fail-closed).
      ValueError: If image input is invalid or corrupt.
    """
    # 1. Preprocess and validate input crop (raises ValueError if invalid)
    tensor = preprocess_face_crop(image_input)

    # 2. Acquire model instance and enforce fail-closed check
    if model is None:
        manager = FaceEmbeddingModel.get_instance()
        if not manager.is_ready_for_verification() and not allow_untrained:
            raise RuntimeError(
                f"Cannot extract face recognition embedding: Model is not initialized with verified "
                f"pretrained weights (current status: {manager.get_model_version()}). "
                f"Fail-closed behavior enforced to prevent random identity projections."
            )
        active_model = manager.get_model()
    else:
        active_model = model

    active_model.eval()

    # 3. Perform inference in inference mode on CPU
    with torch.inference_mode():
        raw_output = active_model(tensor)

    # 4. Flatten and L2 normalize
    normalized = normalize_l2(raw_output)
    return normalized


# ============================================================================
# 6. Database Helper Functions (Template CRUD & Shadow Logging)
# ============================================================================

def save_face_template(
    user_id: int,
    username: str,
    embedding: List[float],
    quality_score: float = 1.0,
    sample_count: int = 3,
    model_version: Optional[str] = None
) -> Dict[str, Any]:
    """
    Saves an enrolled face template embedding in SQLite.
    Enforces fail-closed gate: Refuses to enroll templates under UNTRAINED model version.
    Deactivates any previous active face templates for this user to ensure single active template.
    NEVER saves raw image data.
    """
    manager = FaceEmbeddingModel.get_instance()
    resolved_version = model_version if model_version is not None else manager.get_model_version()

    if resolved_version == MODEL_VERSION_UNTRAINED or not manager.is_ready_for_verification() and model_version is None:
        raise RuntimeError(
            f"Cannot enroll face template: Model is in an uncalibrated state ({resolved_version}). "
            "Refusing to persist invalid/random biometric identity templates."
        )

    is_valid, msg = validate_embedding(embedding)
    if not is_valid:
        raise ValueError(f"Cannot save invalid template embedding: {msg}")

    conn = get_connection()
    cursor = conn.cursor()
    now = datetime.now().isoformat()

    try:
        # Deactivate previous active templates for this user
        cursor.execute(
            "UPDATE face_templates SET is_active = 0 WHERE user_id = ? AND is_active = 1",
            (user_id,)
        )

        cursor.execute("""
            INSERT INTO face_templates (
                user_id, username, embedding_json, model_version, quality_score, sample_count, created_at, is_active
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 1)
        """, (
            user_id,
            username.strip(),
            json.dumps(embedding),
            resolved_version,
            float(quality_score),
            int(sample_count),
            now
        ))
        template_id = cursor.lastrowid
        conn.commit()

        return {
            "id": template_id,
            "user_id": user_id,
            "username": username.strip(),
            "model_version": resolved_version,
            "quality_score": quality_score,
            "sample_count": sample_count,
            "created_at": now,
            "is_active": 1
        }
    finally:
        conn.close()


def get_active_face_template(username: str) -> Optional[Dict[str, Any]]:
    """
    Fetches the active enrolled face template for a given username.
    """
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("""
            SELECT id, user_id, username, embedding_json, model_version, quality_score, sample_count, created_at, is_active
            FROM face_templates
            WHERE username = ? AND is_active = 1
            ORDER BY id DESC LIMIT 1
        """, (username.strip(),))
        row = cursor.fetchone()
        if not row:
            return None

        return {
            "id": row["id"],
            "user_id": row["user_id"],
            "username": row["username"],
            "embedding": json.loads(row["embedding_json"]),
            "model_version": row["model_version"],
            "quality_score": row["quality_score"],
            "sample_count": row["sample_count"],
            "created_at": row["created_at"],
            "is_active": row["is_active"]
        }
    finally:
        conn.close()


def delete_face_template(template_id: int, username: str) -> bool:
    """
    Soft-deletes a face template (sets is_active = 0) with strict username ownership enforcement.
    """
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "SELECT id, username FROM face_templates WHERE id = ? AND is_active = 1",
            (template_id,)
        )
        row = cursor.fetchone()
        if not row:
            return False

        if row["username"].lower() != username.strip().lower():
            return False

        cursor.execute(
            "UPDATE face_templates SET is_active = 0 WHERE id = ?",
            (template_id,)
        )
        conn.commit()
        return True
    finally:
        conn.close()


def get_face_template_by_id(template_id: int) -> Optional[Dict[str, Any]]:
    """
    Fetches a face template by its primary key ID.
    """
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("""
            SELECT id, user_id, username, embedding_json, model_version, quality_score, sample_count, created_at, is_active
            FROM face_templates
            WHERE id = ?
        """, (template_id,))
        row = cursor.fetchone()
        if not row:
            return None
        return {
            "id": row["id"],
            "user_id": row["user_id"],
            "username": row["username"],
            "embedding": json.loads(row["embedding_json"]),
            "model_version": row["model_version"],
            "quality_score": row["quality_score"],
            "sample_count": row["sample_count"],
            "created_at": row["created_at"],
            "is_active": row["is_active"]
        }
    finally:
        conn.close()


def log_face_shadow_verification(
    username: str,
    similarity_score: float,
    threshold: float,
    result: str,
    execution_time_ms: float,
    quality_metrics: Dict[str, Any],
    explanation: str,
    template_id: Optional[int] = None,
    user_id: Optional[int] = None
) -> int:
    """
    Logs an experimental face verification evaluation in the shadow diagnostics ledger.
    Contains zero images and zero raw biometric features.
    """
    conn = get_connection()
    cursor = conn.cursor()
    now = datetime.now().isoformat()
    try:
        cursor.execute("""
            INSERT INTO face_shadow_logs (
                timestamp, user_id, username, template_id, similarity_score, threshold,
                result, execution_time_ms, quality_metrics_json, explanation
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            now,
            user_id,
            username.strip(),
            template_id,
            float(similarity_score),
            float(threshold),
            result,
            float(execution_time_ms),
            json.dumps(quality_metrics),
            explanation
        ))
        log_id = cursor.lastrowid
        conn.commit()
        return log_id
    finally:
        conn.close()


def get_face_shadow_logs(username: str, limit: int = 50, offset: int = 0) -> Tuple[int, List[Dict[str, Any]]]:
    """
    Retrieves shadow verification logs strictly scoped to a specific user.
    Returns (total_user_log_count, paginated_log_records).
    NEVER exposes embeddings or raw image payloads.
    """
    conn = get_connection()
    cursor = conn.cursor()
    uname = username.strip()
    safe_limit = min(100, max(1, int(limit)))
    safe_offset = max(0, int(offset))
    try:
        cursor.execute("SELECT COUNT(*) FROM face_shadow_logs WHERE username = ?", (uname,))
        total_count = cursor.fetchone()[0]

        cursor.execute("""
            SELECT id, timestamp, user_id, username, template_id, similarity_score, threshold,
                   result, execution_time_ms, quality_metrics_json, explanation
            FROM face_shadow_logs
            WHERE username = ?
            ORDER BY id DESC
            LIMIT ? OFFSET ?
        """, (uname, safe_limit, safe_offset))
        rows = cursor.fetchall()

        logs = []
        for r in rows:
            qm = {}
            try:
                qm = json.loads(r["quality_metrics_json"]) if r["quality_metrics_json"] else {}
            except Exception:
                pass
            logs.append({
                "id": r["id"],
                "timestamp": r["timestamp"],
                "user_id": r["user_id"],
                "username": r["username"],
                "template_id": r["template_id"],
                "similarity_score": r["similarity_score"],
                "threshold": r["threshold"],
                "result": r["result"],
                "execution_time_ms": r["execution_time_ms"],
                "quality_metrics": qm,
                "explanation": r["explanation"]
            })
        return total_count, logs
    finally:
        conn.close()
