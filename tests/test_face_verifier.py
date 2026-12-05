"""
Unit and Integration Tests for Phase F-1 Remediation:
Experimental Face Verification Backend Infrastructure, Safe Pretrained Weight Loading,
Cryptographic Integrity, and Fail-Closed Verification Gates.
"""

import io
import math
import json
import base64
import sqlite3
import sys
import os
import tempfile
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from backend.database import get_connection, init_db
from backend.face_verifier import (
    EMBEDDING_DIM,
    PROVISIONAL_RESEARCH_THRESHOLD,
    DEFAULT_WEIGHTS_PATH,
    EXPECTED_VGGFACE2_SHA256,
    MODEL_VERSION_PRETRAINED,
    MODEL_VERSION_UNTRAINED,
    InceptionResnetV1,
    FaceEmbeddingModel,
    compute_file_sha256,
    preprocess_face_crop,
    normalize_l2,
    validate_embedding,
    calculate_cosine_similarity,
    average_embeddings,
    extract_face_embedding,
    save_face_template,
    get_active_face_template,
    delete_face_template,
    log_face_shadow_verification
)


# ============================================================================
# Helpers & Mock Fixtures
# ============================================================================

class MockEmbeddingModel(nn.Module):
    """
    Lightweight deterministic mock neural network for unit tests.
    Avoids heavy computational loads during routine test runs.
    """
    def __init__(self, output_dim: int = 512):
        super().__init__()
        self.output_dim = output_dim
        self.fc = nn.Linear(3 * 160 * 160, output_dim, bias=False)
        nn.init.constant_(self.fc.weight, 0.001)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        flat = x.reshape(batch_size, -1)
        return self.fc(flat)


def create_test_image(width: int = 160, height: int = 160, color: tuple = (120, 150, 180), mode: str = "RGB") -> Image.Image:
    """Creates an in-memory PIL test image."""
    return Image.new(mode, (width, height), color=color)


def create_test_jpeg_bytes(width: int = 160, height: int = 160, color: tuple = (100, 120, 140)) -> bytes:
    """Creates in-memory JPEG bytes."""
    img = create_test_image(width, height, color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def create_test_base64_string(width: int = 160, height: int = 160, with_prefix: bool = True) -> str:
    """Creates a base64 encoded image string."""
    jpeg_bytes = create_test_jpeg_bytes(width, height)
    b64 = base64.b64encode(jpeg_bytes).decode("utf-8")
    if with_prefix:
        return f"data:image/jpeg;base64,{b64}"
    return b64


# ============================================================================
# 1. Pretrained Weights Checkpoint & Fail-Closed Tests
# ============================================================================

def test_pretrained_weights_file_and_checksum_integrity():
    """Verify that the local VGGFace2 weights file exists and passes SHA-256 verification."""
    assert DEFAULT_WEIGHTS_PATH.is_file(), f"Pretrained weights missing at {DEFAULT_WEIGHTS_PATH}"
    actual_sha = compute_file_sha256(DEFAULT_WEIGHTS_PATH)
    assert actual_sha == EXPECTED_VGGFACE2_SHA256, (
        f"Checksum mismatch: expected {EXPECTED_VGGFACE2_SHA256}, got {actual_sha}"
    )


def test_load_pretrained_weights_into_native_model():
    """Verify that the native InceptionResnetV1 model loads the genuine state dict strictly."""
    model = InceptionResnetV1()
    res = model.load_pretrained_weights(DEFAULT_WEIGHTS_PATH, verify_checksum=True)
    assert res["status"] == "loaded"
    assert res["checksum_verified"] is True
    assert res["layers_loaded"] > 700

    # Test forward pass with realistic input
    dummy_input = torch.randn(1, 3, 160, 160)
    with torch.inference_mode():
        out = model(dummy_input)
    assert out.shape == (1, 512)
    assert not torch.isnan(out).any()
    assert not torch.isinf(out).any()


def test_missing_weights_fails_closed():
    """Verify that missing weights checkpoint puts the model in UNTRAINED fail-closed state."""
    manager = FaceEmbeddingModel.get_instance()
    manager.set_weights_path("saved_models/non_existent_dummy_weights.pt")

    try:
        assert manager.is_ready_for_verification() is False
        assert manager.get_model_version() == MODEL_VERSION_UNTRAINED

        img = create_test_image()
        # extract_face_embedding must fail closed with RuntimeError
        with pytest.raises(RuntimeError, match="Fail-closed behavior enforced"):
            extract_face_embedding(img)

        # save_face_template must fail closed with RuntimeError
        with pytest.raises(RuntimeError, match="uncalibrated state"):
            save_face_template(user_id=1, username="test_user", embedding=[1.0] * 512)
    finally:
        manager.reset_model()


def test_corrupt_checkpoint_rejected():
    """Verify that corrupted checkpoint files fail SHA-256 validation and fail closed."""
    manager = FaceEmbeddingModel.get_instance()
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
        tmp.write(b"this is corrupt non-checkpoint data")
        tmp_path = Path(tmp.name)

    try:
        # Direct load should raise ValueError
        model = InceptionResnetV1()
        with pytest.raises(ValueError, match="integrity verification failed"):
            model.load_pretrained_weights(tmp_path, verify_checksum=True)

        # Setting path on manager should result in fail-closed state
        manager.set_weights_path(tmp_path)
        assert manager.is_ready_for_verification() is False
        assert manager.get_model_version() == MODEL_VERSION_UNTRAINED
    finally:
        tmp_path.unlink()
        manager.reset_model()


def test_incompatible_checkpoint_shapes_rejected():
    """Verify that a state dict with mismatched parameter dimensions is strictly rejected."""
    model = InceptionResnetV1()
    incompatible_sd = {"conv2d_1a.conv.weight": torch.randn(10, 10, 3, 3)}

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
        torch.save(incompatible_sd, tmp.name)
        tmp_path = Path(tmp.name)

    try:
        with pytest.raises(ValueError, match="incompatible with InceptionResnetV1"):
            model.load_pretrained_weights(tmp_path, verify_checksum=False)
    finally:
        tmp_path.unlink()


def test_no_silent_fallback_to_random_weights():
    """Verify that when pretrained weights cannot be loaded, the system NEVER falls back to random weights."""
    manager = FaceEmbeddingModel.get_instance()
    manager.set_weights_path("saved_models/non_existent_weights.pt")

    try:
        model = manager.get_model()
        # Even though a PyTorch module exists for code execution, the manager refuses to mark it ready
        assert manager.is_ready_for_verification() is False
        assert manager.get_model_version() == MODEL_VERSION_UNTRAINED

        # Explicitly verify that extract_face_embedding refuses to execute without allow_untrained=True
        img = create_test_image()
        with pytest.raises(RuntimeError, match="Fail-closed behavior enforced"):
            extract_face_embedding(img)
    finally:
        manager.reset_model()


# ============================================================================
# 2. Model Loader Lifecycle & Singleton Tests
# ============================================================================

def test_face_model_lazy_initialization():
    """Verify that FaceEmbeddingModel does not load until get_model is called."""
    manager = FaceEmbeddingModel.get_instance()
    manager.reset_model()
    assert manager._model is None

    mock = MockEmbeddingModel()
    manager.set_model(mock, is_pretrained=True, model_version="Mock-Model")
    retrieved = manager.get_model()
    assert retrieved is mock
    assert not retrieved.training
    assert manager.is_ready_for_verification() is True
    assert manager.get_model_version() == "Mock-Model"
    manager.reset_model()


def test_face_model_singleton():
    """Verify that get_instance returns the identical singleton instance."""
    m1 = FaceEmbeddingModel.get_instance()
    m2 = FaceEmbeddingModel.get_instance()
    assert m1 is m2


def test_face_model_eval_mode():
    """Verify that injected and loaded models are placed in eval() mode on CPU."""
    manager = FaceEmbeddingModel.get_instance()
    mock = MockEmbeddingModel()
    mock.train()  # Explicitly set to training mode
    manager.set_model(mock)
    model = manager.get_model()
    assert not model.training
    manager.reset_model()


def test_native_inception_resnet_architecture_output_shape():
    """Verify the native InceptionResnetV1 module output shape and forward pass."""
    model = InceptionResnetV1()
    model.eval()
    dummy_input = torch.randn(1, 3, 160, 160)
    with torch.inference_mode():
        output = model(dummy_input)
    assert output.shape == (1, 512)
    assert not torch.isnan(output).any()
    assert not torch.isinf(output).any()


# ============================================================================
# 3. Image Preprocessing Tests
# ============================================================================

def test_preprocess_face_crop_pil_image():
    """Verify preprocessing of PIL Image input."""
    img = create_test_image(200, 200, (100, 150, 200), mode="RGB")
    tensor = preprocess_face_crop(img)
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (1, 3, 160, 160)
    assert tensor.dtype == torch.float32
    assert tensor.min() >= -2.0
    assert tensor.max() <= 2.0


def test_preprocess_face_crop_rgba_conversion():
    """Verify that RGBA images with transparency are cleanly converted to 3-channel RGB."""
    img_rgba = create_test_image(160, 160, (50, 100, 150, 255), mode="RGBA")
    tensor = preprocess_face_crop(img_rgba)
    assert tensor.shape == (1, 3, 160, 160)


def test_preprocess_face_crop_bytes():
    """Verify preprocessing of raw JPEG bytes."""
    jpeg_bytes = create_test_jpeg_bytes(180, 180)
    tensor = preprocess_face_crop(jpeg_bytes)
    assert tensor.shape == (1, 3, 160, 160)


def test_preprocess_face_crop_base64():
    """Verify preprocessing of base64 strings with and without prefix."""
    b64_with_prefix = create_test_base64_string(160, 160, with_prefix=True)
    tensor1 = preprocess_face_crop(b64_with_prefix)
    assert tensor1.shape == (1, 3, 160, 160)

    b64_raw = create_test_base64_string(160, 160, with_prefix=False)
    tensor2 = preprocess_face_crop(b64_raw)
    assert tensor2.shape == (1, 3, 160, 160)


def test_preprocess_face_crop_numpy_array():
    """Verify preprocessing of numpy arrays."""
    arr = np.full((160, 160, 3), 128, dtype=np.uint8)
    tensor = preprocess_face_crop(arr)
    assert tensor.shape == (1, 3, 160, 160)


def test_preprocess_face_crop_rejects_invalid_inputs():
    """Verify rejection of empty, malformed, or inappropriate inputs."""
    # None input
    with pytest.raises(ValueError, match="Image input cannot be None"):
        preprocess_face_crop(None)

    # Empty bytes
    with pytest.raises(ValueError, match="empty"):
        preprocess_face_crop(b"")

    # Corrupt bytes
    with pytest.raises(ValueError, match="Malformed or corrupt"):
        preprocess_face_crop(b"not-an-image-payload-at-all")

    # Unsupported types
    with pytest.raises(TypeError, match="Unsupported image input type"):
        preprocess_face_crop(12345)

    with pytest.raises(TypeError, match="Unsupported image input type"):
        preprocess_face_crop({"image": "test"})

    # Too small image (< 20x20)
    tiny_img = create_test_image(10, 10)
    with pytest.raises(ValueError, match="too small"):
        preprocess_face_crop(tiny_img)

    # Empty numpy array
    empty_arr = np.zeros((0, 0, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="empty"):
        preprocess_face_crop(empty_arr)


# ============================================================================
# 4. Embedding Extraction & Normalization Tests
# ============================================================================

def test_extract_face_embedding_with_real_pretrained_weights():
    """Verify extract_face_embedding using genuine loaded VGGFace2 weights."""
    manager = FaceEmbeddingModel.get_instance()
    manager.reset_model()  # Clears and reloads default verified weights
    img = create_test_image()
    emb = extract_face_embedding(img)

    assert isinstance(emb, list)
    assert len(emb) == EMBEDDING_DIM
    assert all(isinstance(x, float) for x in emb)
    assert all(math.isfinite(x) for x in emb)

    norm = np.linalg.norm(emb)
    assert pytest.approx(norm, abs=1e-5) == 1.0


def test_extract_face_embedding_dimensionality_and_norm_mock():
    """Verify that extract_face_embedding with mock model returns 512-d unit-norm vector."""
    mock = MockEmbeddingModel()
    img = create_test_image()
    emb = extract_face_embedding(img, model=mock)

    assert isinstance(emb, list)
    assert len(emb) == EMBEDDING_DIM
    assert all(isinstance(x, float) for x in emb)

    norm = np.linalg.norm(emb)
    assert pytest.approx(norm, abs=1e-5) == 1.0


def test_normalize_l2_correctness():
    """Verify that normalize_l2 scales any arbitrary non-zero vector to unit norm."""
    vec = [2.0] * EMBEDDING_DIM
    normed = normalize_l2(vec)
    assert len(normed) == EMBEDDING_DIM
    assert pytest.approx(np.linalg.norm(normed), abs=1e-5) == 1.0


def test_normalize_l2_rejects_zero_norm():
    """Verify that zero-norm vectors raise ValueError."""
    zero_vec = [0.0] * EMBEDDING_DIM
    with pytest.raises(ValueError, match="Zero-norm vector"):
        normalize_l2(zero_vec)


def test_normalize_l2_rejects_non_finite_values():
    """Verify that NaN and Inf are rejected by normalize_l2."""
    nan_vec = [1.0] * EMBEDDING_DIM
    nan_vec[10] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        normalize_l2(nan_vec)

    inf_vec = [1.0] * EMBEDDING_DIM
    inf_vec[20] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        normalize_l2(inf_vec)

    neg_inf_vec = [1.0] * EMBEDDING_DIM
    neg_inf_vec[30] = float("-inf")
    with pytest.raises(ValueError, match="non-finite"):
        normalize_l2(neg_inf_vec)


def test_normalize_l2_rejects_wrong_length():
    """Verify that vectors not equal to EMBEDDING_DIM raise ValueError."""
    short_vec = [1.0] * 128
    with pytest.raises(ValueError, match=f"Expected vector of length {EMBEDDING_DIM}"):
        normalize_l2(short_vec)

    long_vec = [1.0] * 513
    with pytest.raises(ValueError, match=f"Expected vector of length {EMBEDDING_DIM}"):
        normalize_l2(long_vec)


# ============================================================================
# 5. Embedding Validation & Cosine Similarity Tests
# ============================================================================

def test_validate_embedding_valid():
    """Verify that a valid normalized 512-d vector passes validation."""
    valid_vec = normalize_l2([1.0] * EMBEDDING_DIM)
    is_valid, msg = validate_embedding(valid_vec)
    assert is_valid is True
    assert "Valid" in msg


def test_validate_embedding_invalid():
    """Verify that malformed embeddings fail validation with informative message."""
    assert validate_embedding([1.0] * 256)[0] is False
    assert validate_embedding("not-a-vector")[0] is False

    nan_vec = normalize_l2([1.0] * EMBEDDING_DIM)
    nan_vec[5] = float("nan")
    assert validate_embedding(nan_vec)[0] is False

    assert validate_embedding([0.0] * EMBEDDING_DIM)[0] is False

    unnormed = [10.0 / math.sqrt(EMBEDDING_DIM)] * EMBEDDING_DIM
    is_valid, msg = validate_embedding(unnormed)
    assert is_valid is False
    assert "not unit L2 normalized" in msg


def test_calculate_cosine_similarity_identical_vectors():
    """Cosine similarity of identical unit vectors must be exactly 1.0."""
    v1 = normalize_l2([1.0] * EMBEDDING_DIM)
    sim = calculate_cosine_similarity(v1, v1)
    assert pytest.approx(sim, abs=1e-5) == 1.0


def test_calculate_cosine_similarity_opposite_vectors():
    """Cosine similarity of opposite unit vectors must be exactly -1.0."""
    v1 = normalize_l2([1.0] * EMBEDDING_DIM)
    v2 = [-x for x in v1]
    sim = calculate_cosine_similarity(v1, v2)
    assert pytest.approx(sim, abs=1e-5) == -1.0


def test_calculate_cosine_similarity_orthogonal_vectors():
    """Cosine similarity of orthogonal vectors must be approximately 0.0."""
    v1 = [0.0] * EMBEDDING_DIM
    v2 = [0.0] * EMBEDDING_DIM
    v1[0] = 1.0
    v2[1] = 1.0
    sim = calculate_cosine_similarity(v1, v2)
    assert pytest.approx(sim, abs=1e-5) == 0.0


def test_calculate_cosine_similarity_bounded_stability():
    """Verify that cosine similarity is strictly bounded in [-1.0, 1.0]."""
    v1 = normalize_l2([1.0] * EMBEDDING_DIM)
    sim = calculate_cosine_similarity(v1, v1)
    assert -1.0 <= sim <= 1.0


def test_calculate_cosine_similarity_rejects_invalid_embeddings():
    """Verify that calculate_cosine_similarity raises ValueError on invalid embeddings."""
    v_valid = normalize_l2([1.0] * EMBEDDING_DIM)
    v_invalid = [0.0] * EMBEDDING_DIM
    with pytest.raises(ValueError, match="invalid"):
        calculate_cosine_similarity(v_valid, v_invalid)
    with pytest.raises(ValueError, match="invalid"):
        calculate_cosine_similarity(v_invalid, v_valid)


# ============================================================================
# 6. Multi-Embedding Averaging Tests
# ============================================================================

def test_average_embeddings_identical():
    """Averaging 3 identical embeddings produces the identical embedding."""
    v1 = normalize_l2([0.5] * EMBEDDING_DIM)
    averaged = average_embeddings([v1, v1, v1])
    assert pytest.approx(calculate_cosine_similarity(v1, averaged), abs=1e-5) == 1.0
    assert pytest.approx(np.linalg.norm(averaged), abs=1e-5) == 1.0


def test_average_embeddings_orthogonal():
    """Averaging distinct orthogonal embeddings produces a normalized unit vector."""
    v1 = [0.0] * EMBEDDING_DIM
    v2 = [0.0] * EMBEDDING_DIM
    v1[0] = 1.0
    v2[1] = 1.0
    averaged = average_embeddings([v1, v2])
    assert pytest.approx(np.linalg.norm(averaged), abs=1e-5) == 1.0
    assert pytest.approx(averaged[0], abs=1e-4) == math.sqrt(0.5)
    assert pytest.approx(averaged[1], abs=1e-4) == math.sqrt(0.5)


def test_average_embeddings_rejects_empty():
    """Averaging an empty list raises ValueError."""
    with pytest.raises(ValueError, match="At least 1 valid embedding is required"):
        average_embeddings([])


def test_average_embeddings_rejects_invalid_element():
    """Averaging fails if any element is invalid."""
    v1 = normalize_l2([1.0] * EMBEDDING_DIM)
    v_bad = [0.0] * EMBEDDING_DIM
    with pytest.raises(ValueError, match="Embedding at index 1 is invalid"):
        average_embeddings([v1, v_bad])


# ============================================================================
# 7. Database Schema & Foreign Key Integrity Tests
# ============================================================================

@pytest.fixture
def clean_db_user():
    """Creates a temporary test user in SQLite and yields (user_id, username)."""
    init_db()
    conn = get_connection()
    cur = conn.cursor()
    test_username = f"test_face_user_{int(math.floor(np.random.rand() * 100000))}"
    cur.execute(
        "INSERT INTO users (username, password_hash, full_name, created_at) VALUES (?, ?, ?, ?)",
        (test_username, "dummy_hash", "Test Face User", "2026-01-01T00:00:00")
    )
    user_id = cur.lastrowid
    conn.commit()
    conn.close()

    yield user_id, test_username

    # Teardown
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM users WHERE id = ?", (user_id,))
    conn.commit()
    conn.close()


def test_database_table_schemas_exist():
    """Verify that face_templates and face_shadow_logs tables exist in SQLite."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name IN ('face_templates', 'face_shadow_logs')")
    names = [r[0] for r in cur.fetchall()]
    conn.close()
    assert "face_templates" in names
    assert "face_shadow_logs" in names


def test_save_and_get_face_template(clean_db_user):
    """Test saving and retrieving an active face template with pretrained model version."""
    user_id, username = clean_db_user
    emb = normalize_l2([1.0] * EMBEDDING_DIM)

    saved = save_face_template(
        user_id=user_id,
        username=username,
        embedding=emb,
        quality_score=0.98,
        sample_count=3,
        model_version=MODEL_VERSION_PRETRAINED
    )

    assert saved["id"] is not None
    assert saved["username"] == username
    assert saved["quality_score"] == 0.98
    assert saved["model_version"] == MODEL_VERSION_PRETRAINED

    retrieved = get_active_face_template(username)
    assert retrieved is not None
    assert retrieved["id"] == saved["id"]
    assert retrieved["is_active"] == 1
    assert len(retrieved["embedding"]) == EMBEDDING_DIM
    assert pytest.approx(calculate_cosine_similarity(retrieved["embedding"], emb), abs=1e-5) == 1.0


def test_save_template_deactivates_previous_active_template(clean_db_user):
    """Saving a second template deactivates the earlier template for that user."""
    user_id, username = clean_db_user
    emb1 = normalize_l2([1.0] * EMBEDDING_DIM)
    emb2 = normalize_l2([2.0] * EMBEDDING_DIM)

    t1 = save_face_template(user_id=user_id, username=username, embedding=emb1, model_version=MODEL_VERSION_PRETRAINED)
    t2 = save_face_template(user_id=user_id, username=username, embedding=emb2, model_version=MODEL_VERSION_PRETRAINED)

    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, is_active FROM face_templates WHERE user_id = ?", (user_id,))
    rows = cur.fetchall()
    conn.close()

    states = {r["id"]: r["is_active"] for r in rows}
    assert states[t1["id"]] == 0  # Deactivated
    assert states[t2["id"]] == 1  # Active


def test_delete_face_template_ownership_enforcement(clean_db_user):
    """Deleting a template requires matching the username ownership."""
    user_id, username = clean_db_user
    emb = normalize_l2([1.0] * EMBEDDING_DIM)
    saved = save_face_template(user_id=user_id, username=username, embedding=emb, model_version=MODEL_VERSION_PRETRAINED)

    # Impostor attempt
    unauthorized = delete_face_template(saved["id"], "wrong_user")
    assert unauthorized is False

    # Template must still be active
    active = get_active_face_template(username)
    assert active is not None

    # Owner attempt
    authorized = delete_face_template(saved["id"], username)
    assert authorized is True
    assert get_active_face_template(username) is None


def test_log_face_shadow_verification(clean_db_user):
    """Test logging an experimental shadow evaluation in the face_shadow_logs table."""
    user_id, username = clean_db_user
    log_id = log_face_shadow_verification(
        username=username,
        similarity_score=0.885,
        threshold=PROVISIONAL_RESEARCH_THRESHOLD,
        result="MATCH",
        execution_time_ms=42.5,
        quality_metrics={"yaw": 2.1, "pitch": -1.4, "sharpness": 115.0},
        explanation="High facial biometric alignment exceeding provisional threshold.",
        user_id=user_id
    )

    assert log_id > 0
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM face_shadow_logs WHERE id = ?", (log_id,))
    row = cur.fetchone()
    conn.close()

    assert row is not None
    assert row["username"] == username
    assert row["similarity_score"] == 0.885
    assert row["result"] == "MATCH"
    assert "yaw" in row["quality_metrics_json"]


def test_foreign_key_cascade_deletion(clean_db_user):
    """Verify that deleting a user from `users` cascades to delete their `face_templates`."""
    user_id, username = clean_db_user
    emb = normalize_l2([1.0] * EMBEDDING_DIM)
    saved = save_face_template(user_id=user_id, username=username, embedding=emb, model_version=MODEL_VERSION_PRETRAINED)

    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM users WHERE id = ?", (user_id,))
    conn.commit()

    cur.execute("SELECT COUNT(*) FROM face_templates WHERE user_id = ?", (user_id,))
    count = cur.fetchone()[0]
    conn.close()

    assert count == 0


def test_foreign_key_set_null_on_shadow_logs(clean_db_user):
    """Verify that deleting a face template sets template_id to NULL on associated shadow logs."""
    user_id, username = clean_db_user
    emb = normalize_l2([1.0] * EMBEDDING_DIM)
    saved = save_face_template(user_id=user_id, username=username, embedding=emb, model_version=MODEL_VERSION_PRETRAINED)

    log_id = log_face_shadow_verification(
        username=username,
        similarity_score=0.75,
        threshold=0.72,
        result="MATCH",
        execution_time_ms=38.0,
        quality_metrics={},
        explanation="Test explanation",
        template_id=saved["id"],
        user_id=user_id
    )

    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM face_templates WHERE id = ?", (saved["id"],))
    conn.commit()

    cur.execute("SELECT template_id FROM face_shadow_logs WHERE id = ?", (log_id,))
    row = cur.fetchone()
    conn.close()

    assert row is not None
    assert row["template_id"] is None
