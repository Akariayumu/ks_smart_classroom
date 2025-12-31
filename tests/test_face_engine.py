import os
import numpy as np
import pytest


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


_FACE_SKIP_REASON = (
    "Heavy InsightFace tests are disabled by default. "
    "Enable with: cmd.exe -> set RUN_FACE_TESTS=1 && pytest ... ; "
    "PowerShell -> $env:RUN_FACE_TESTS='1'; pytest ... (do NOT use `set` in PowerShell)."
)


@pytest.mark.skipif(not _env_truthy("RUN_FACE_TESTS"), reason=_FACE_SKIP_REASON)
def test_face_engine_detect_positive():
    assert _env_truthy("RUN_FACE_TESTS"), _FACE_SKIP_REASON

    from face_engine import FaceEngine

    engine = FaceEngine(use_gpu=False)
    known = {}

    img_path = os.path.join("classroom", "41.jpg")
    assert os.path.exists(img_path), f"Missing test image: {img_path}"

    detected_names, drawn, info = engine.detect_and_return_info(img_path, known)
    assert isinstance(detected_names, list)
    assert len(info) > 0
    assert drawn is not None


@pytest.mark.skipif(not _env_truthy("RUN_FACE_TESTS"), reason=_FACE_SKIP_REASON)
def test_face_engine_detect_negative():
    assert _env_truthy("RUN_FACE_TESTS"), _FACE_SKIP_REASON

    from face_engine import FaceEngine

    engine = FaceEngine(use_gpu=False)
    known = {}

    # pure black image
    black = np.zeros((480, 640, 3), dtype=np.uint8)
    detected_names, drawn, info = engine.detect_and_return_info(black, known)

    assert detected_names == []
    assert isinstance(info, list)
    assert len(info) == 0
    assert drawn is not None
