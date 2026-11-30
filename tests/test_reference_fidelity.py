"""Embedding recipe vs HF transformers reference. Needs provisioned models (see README); skipped otherwise.
Models dir: $LUPA_MODELS_DIR or ./models. Optional $LUPA_ORT_PROVIDER (e.g. DmlExecutionProvider)."""
import os
from pathlib import Path

import pytest

import embedding
from tools import compare_reference

MODELS = Path(os.environ.get("LUPA_MODELS_DIR", compare_reference.ROOT / "models"))


@pytest.mark.skipif(not (MODELS / embedding.TEXT_ENCODER).exists(), reason=f"no models in {MODELS}")
def test_recipe_matches_hf_reference():
    report, failures = compare_reference.check(MODELS, os.environ.get("LUPA_ORT_PROVIDER", "CPUExecutionProvider"))
    assert not failures, "\n".join(report + failures)
