"""Run the A24 water-dimer interaction through every MLIP worker."""

import os
from pathlib import Path

import pytest

from mlip_worker_server import WORKER_CLASSES
from tests._cuby import CUBY_DIR, HOME, conda_env, run_cuby, table_energy


# Six atoms exercise E(AB) - E(A) - E(B) without a large protein complex.
CASES = [
    ("torchmd", "pm6-ml", HOME / "bin/mopac-ml/models/PM6-ML_correction_seed8_best.ckpt"),
    ("aimnet", "aimnet2", "aimnet2"),
    ("fairchem", "fairchem", CUBY_DIR / "interfaces/fairchem/models/uma-s-1p2.pt"),
    ("fennol", "fennol", CUBY_DIR / "interfaces/fennol/models/fennix-bio1S.fnx"),
    ("mace", "mace", HOME / "Documents/Projects/Rezac/mace-off-0.2/mace_off23/MACE-OFF23_small.model"),
    ("orbital", "orbital", "orb-v3-conservative-omol"),
    ("mlatom", "mlatom", "AIQM2"),
    ("so3lr", "solar", "so3lr-tauri-s"),
    ("nequip", "nequip", HOME / "Documents/Projects/Rezac/nequip-allegro-delta/models/weighted_loss_stratified_zero_shift/seed_1/best-compiled-aot-cpu.nequip.pt2"),
    ("ubio", "mfm", HOME / "bin/UBio-MolFM/ubio-molfm-v1.5/molfm-v1p5-stage-3.pt"),
    ("amp", "amp_bms", HOME / "bin/amp_bms/source/model_weights/MIN_state_dict"),
]
LOCAL_PYTHONPATH = {
    "mlatom": HOME / "bin/aitomic_pkg",
    "ubio": HOME / "bin/UBio-MolFM/src",
}


def test_all_workers_have_an_interaction_case():
    assert {backend for backend, _, _ in CASES} == set(WORKER_CLASSES)


@pytest.mark.parametrize("backend,env_name,model", CASES, ids=[case[0] for case in CASES])
def test_water_dimer_interaction_energy(backend, env_name, model, tmp_path):
    env_dir = conda_env(env_name)
    if env_dir is None:
        pytest.skip(f"Conda environment {env_name} is not installed")
    if isinstance(model, Path) and not model.is_file():
        pytest.skip(f"Model file is not installed: {model}")
    source = LOCAL_PYTHONPATH.get(backend)
    if source is not None and not source.is_dir():
        pytest.skip(f"Backend source is not installed: {source}")
    if not (CUBY_DIR / "data/datasets/a24.yaml").is_file():
        pytest.skip("A24 dataset is not installed")

    env_extra = {}
    if source is not None:
        env_extra["PYTHONPATH"] = f"{source}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"
    if backend == "mlatom":
        dftd4 = env_dir / "bin/dftd4"
        if not dftd4.is_file():
            pytest.skip(f"AIQM2 requires DFT-D4: {dftd4}")
        env_extra["dftd4bin"] = str(dftd4)

    input_yaml = f"""\
job: dataset
dataset: A24
dataset_select_name: "^02 water dimer$"
dataset_print: [table]

interface: mlip
method: mlip
mlip_backend: {backend}
mlip_model: {model}
mlip_device: cpu
mlip_server: http
mlip_cpu_threads: 1
"""
    output = run_cuby(input_yaml, env_name, tmp_path, env_extra=env_extra)
    assert "Selected 1 out of 24 data set entries" in output, output[-6000:]
    table_energy(output, "02 water dimer")
