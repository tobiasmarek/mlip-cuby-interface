"""Check precision validation and backend model-loading arguments."""

import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from mlip_workers import FennolWorker, MACEWorker, MlatomWorker
from tests._cuby import CUBY_DIR, run_cuby


def test_invalid_cli_precision_is_rejected():
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parents[1] / "mlip_worker_server.py"),
         "--backend", "mace", "--model", "unused",
         "--port", "8000", "--precision", "16"],
        capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "invalid choice" in result.stderr


def test_unsupported_precision_reaches_worker(tmp_path):
    if not (CUBY_DIR / "data/datasets/a24.yaml").is_file():
        pytest.skip("A24 dataset is not installed")
    input_yaml = """\
job: dataset
dataset: A24
dataset_select_name: "^02 water dimer$"

interface: mlip
method: mlip
mlip_backend: aimnet
mlip_model: aimnet2
mlip_device: cpu
mlip_precision: '64'
mlip_server: http
mlip_cpu_threads: 1
"""
    run_cuby(input_yaml, "aimnet2", tmp_path,
             expected_error="does not support mlip_precision=64")


@pytest.mark.parametrize("precision", ["32", "64"])
def test_unsupported_worker_rejects_explicit_precision(precision):
    with pytest.raises(ValueError, match="does not support mlip_precision"):
        MlatomWorker(model_path="unused", precision=precision)


@pytest.mark.parametrize("precision", ["auto", "32", "64"])
def test_fennol_precision_argument(precision):
    worker = FennolWorker(model_path="unused", precision=precision)
    calls = []
    worker._predictor_cache = {}
    worker._calculator_cls = lambda **kwargs: calls.append(kwargs)

    worker._predictor(0)

    expected = {"model": "unused", "verbose": False, "total_charge": 0}
    if precision != "auto":
        expected["use_float64"] = precision == "64"
    assert calls == [expected]


@pytest.mark.parametrize("precision", ["auto", "32", "64"])
@pytest.mark.parametrize(
    "model_name,calculator",
    [
        ("weights.model", "MACECalculator"),
        ("mace-polar", "mace_polar"),
        ("mace-off", "mace_off"),
        ("mace-omol", "mace_omol"),
    ],
)
def test_mace_precision_argument(monkeypatch, precision, model_name, calculator):
    calls = []
    fake_mace = ModuleType("mace")
    fake_mace.__path__ = []
    fake_calculators = ModuleType("mace.calculators")
    for name in ("MACECalculator", "mace_polar", "mace_off", "mace_anicc", "mace_omol", "mace_mp"):
        setattr(fake_calculators, name, lambda _name=name, **kwargs: calls.append((_name, kwargs)))
    monkeypatch.setitem(sys.modules, "torch", ModuleType("torch"))
    monkeypatch.setitem(sys.modules, "mace", fake_mace)
    monkeypatch.setitem(sys.modules, "mace.calculators", fake_calculators)

    worker = MACEWorker(model_path=model_name, device="cpu", precision=precision)
    monkeypatch.setattr(worker, "setup_torch_runtime", lambda torch: "cpu")
    worker.load()

    expected = {"device": "cpu"}
    expected["model_paths" if calculator == "MACECalculator" else "model"] = (
        "extra_large" if calculator == "mace_omol" else model_name
    )
    if precision != "auto":
        expected["default_dtype"] = f"float{precision}"
    assert calls == [(calculator, expected)]
