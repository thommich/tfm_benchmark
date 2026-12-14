"""Opt-in checkpoint smoke test: TABTUNE_REAL_SMOKE=1 pytest -q tests/test_real_smoke.py."""

import hashlib
import os

import pandas as pd
import pytest

from tabtune_baseline import BenchmarkConfig
from tabtune_baseline.worker import execute_model
from test_baseline import local_plan


@pytest.mark.skipif(os.getenv("TABTUNE_REAL_SMOKE") != "1", reason="Downloads a TabTune checkpoint")
def test_real_tabpfn_zero_shot(tmp_path):
    df = pd.DataFrame({
        "id": list(range(16)),
        "feature": [0, 1, 0, 1] * 4,
        "target": [0, 1, 0, 1] * 4,
        "date": pd.date_range("2025-01-01", periods=16, freq="MS"),
    })
    plan = local_plan(df, BenchmarkConfig("id", "target", "date", oot_months=4, seed=1, prediction_batch_rows=2))
    model = next(m for m in plan.models if m.name == "TabPFN")
    assert model.status == "ready"
    result = execute_model(df, plan, model, tmp_path / "scores.parquet")
    assert result["scored_rows"] == 4
    assert result["probability_order"] == [0, 1]
    assert result["checkpoint"]["resolution"] == "local_file"
    assert len(result["checkpoint"]["sha256"]) == 64
    assert -1 <= result["gini"] <= 1

    # Verify the vendored pretrained model is unchanged by prediction.
    from tabtune import TabularPipeline
    pipeline = TabularPipeline("TabPFN", task_type="classification",
                               tuning_strategy="inference", license_mode="commercial",
                               tuning_params={"device": "cpu"})
    pipeline.fit(df.loc[:11, ["feature"]], df.loc[:11, "target"])

    def weights_hash():
        digest = hashlib.sha256()
        for name, tensor in pipeline.model.model_.state_dict().items():
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    before = weights_hash()
    pipeline.predict_proba(df.loc[12:, ["feature"]])
    assert weights_hash() == before
