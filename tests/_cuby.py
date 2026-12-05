"""Shared Cuby4 runner and dataset-table parser for integration tests."""

import math
import os
from pathlib import Path
import re
import subprocess

import pytest


CUBY_DIR = Path(__file__).resolve().parents[3]
CUBY4 = CUBY_DIR / "cuby4"
HOME = Path.home()


def conda_env(name):
    roots = [Path(p) for p in os.environ.get("CONDA_ENVS_PATH", "").split(os.pathsep) if p]
    roots += [HOME / "miniconda3/envs", HOME / "miniforge3/envs", HOME / "mambaforge/envs"]
    return next((root / name for root in roots if (root / name / "bin/python3").is_file()), None)


def run_cuby(input_yaml, env_name, workdir, env_extra=None, expected_error=None):
    env_dir = conda_env(env_name)
    if env_dir is None:
        pytest.skip(f"Conda environment {env_name} is not installed")
    if not CUBY4.is_file():
        pytest.skip("Cuby4 is not installed")

    input_file = workdir / "input.yaml"
    input_file.write_text(input_yaml)
    env = os.environ.copy()
    env["PATH"] = f"{env_dir / 'bin'}{os.pathsep}{env.get('PATH', '')}"
    env["CONDA_PREFIX"] = str(env_dir)
    env["CONDA_DEFAULT_ENV"] = env_name
    env["CUBY_DIR"] = str(CUBY_DIR)
    env.update(env_extra or {})
    result = subprocess.run(
        [str(CUBY4), str(input_file)], cwd=workdir, env=env,
        capture_output=True, text=True, timeout=300,
    )
    output = result.stdout + result.stderr
    if expected_error is None:
        assert result.returncode == 0, output[-6000:]
    else:
        assert result.returncode != 0, output[-6000:]
        assert expected_error in output, output[-6000:]
    return output


def table_energy(output, name):
    row = re.search(rf"^{re.escape(name)}\s+([-+]?\d+\.\d+)\s+[-+]?\d+\.\d+", output, re.MULTILINE)
    assert row, output[-6000:]
    energy = float(row.group(1))
    assert math.isfinite(energy)
    return energy
