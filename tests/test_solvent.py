"""Verify solvent selection and compare Cuby with direct worker evaluations."""

import json
import math
import os
from pathlib import Path
import subprocess
import tarfile
from types import SimpleNamespace

import pytest

from mlip_worker_server import WorkerService
from mlip_workers import AimnetWorker, MACEWorker, MlatomWorker
from tests._cuby import CUBY_DIR, HOME, conda_env, run_cuby, table_energy


@pytest.mark.parametrize("solvent", [None, "", "   ", " Water "])
@pytest.mark.parametrize("method", ["AIQM2", "AIQM3"])
def test_aiqm_solvent_reaches_baseline(method, solvent):
    worker = MlatomWorker(method, solvent=solvent, cpu_threads=2)
    calls = []

    def methods(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(warning=True)

    worker._mlip_module = SimpleNamespace(models=SimpleNamespace(methods=methods))
    worker._get_predictor(method)
    baseline = {"etemp": 500, "unlimited_stack_size": True, "nthreads": 2}
    if solvent and solvent.strip():
        baseline["solvent"] = "water"
    assert calls == [{"method": method, "baseline_kwargs": baseline}]


def test_reject_unsupported_solvent_settings():
    with pytest.raises(ValueError, match="does not support mlip_solvent"):
        MACEWorker("unused", solvent="water")
    with pytest.raises(ValueError, match="AIQM2 or AIQM3"):
        MlatomWorker("uaiqm_optimal", solvent="water").load()
    with pytest.raises(ValueError, match="requires mlip_model=aimnet2_2025"):
        AimnetWorker("aimnet2", solvent="water").load()
    with pytest.raises(ValueError, match="only supports water"):
        AimnetWorker("b973c_cpcm_ens_f.jpt", solvent="methanol").load()


@pytest.mark.parametrize("started,requested", [("", " Water "), ("water", "")])
def test_cpcm_reuse_uses_effective_solvent(started, requested):
    model = "b973c_cpcm_ens_f.jpt"
    worker = AimnetWorker(model, solvent=started)
    service = WorkerService(worker)
    request = {"cmd": "check_solvent_config", "backend": "aimnet",
               "model": model, "solvent": requested}
    assert worker.solvent == "water"
    assert service.handle(request) == ({"status": "ok", "result": "OK"}, False)

    response, stop = service.handle(request | {"model": "aimnet2_2025", "solvent": ""})
    assert not stop
    assert response == {"status": "error",
                        "error": "Conflicting model or solvent settings for the running worker"}


def test_anysolv_adds_energy_and_requested_forces():
    torch = pytest.importorskip("torch")
    worker = AimnetWorker("aimnet2_2025", solvent="water")
    worker._torch = torch
    worker._runtime_device = "cpu"
    atoms = SimpleNamespace(numbers=[8], positions=[[0, 0, 0]])
    calls = []

    def predict(values, **kwargs):
        calls.append((values, kwargs))
        return 2.0, [[1.0, -2.0, 3.0]]

    worker._anysolv = predict
    results = {"energy": torch.tensor([3.0]), "forces": torch.zeros((1, 3))}
    worker._add_solvation(atoms, 1, True, results)
    worker._add_solvation(atoms, 1, False, results)
    assert results["energy"].item() == 7.0
    assert results["forces"].tolist() == [[1.0, -2.0, 3.0]]
    assert calls == [
        ((atoms.numbers, atoms.positions), dict(charge=1, spin=1, solvent="water",
                                                checkpoint="model_compact", device="cpu"))
    ] * 2


def fragment_jobs():
    archive_path = CUBY_DIR / "data/geometries/PLFrag547.tar"
    if not archive_path.is_file():
        pytest.skip("PLFrag547 geometries are not installed")
    with tarfile.open(archive_path) as archive:
        raw = archive.extractfile("2CET_04.pdb").read().decode()
    protein, ligand = [], []
    for line in raw.splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            fragment = ligand if line[17:20].lower() == "unk" else protein
            element = line[12:16].strip()[0]  # 2CET_04 contains only CHNO.
            fragment.append(f"{element} {line[30:38]} {line[38:46]} {line[46:54]}")
    return [
        (f"{len(atoms)}\n2CET_04\n" + "\n".join(atoms) + "\n", charge)
        for atoms, charge in ((protein + ligand, 1), (protein, 0), (ligand, 1))
    ]


@pytest.mark.parametrize("model,solvent", [
    ("AIQM2", None), ("AIQM2", "water"), ("AIQM3", None), ("AIQM3", "water"),
    ("aimnet2_2025", None), ("aimnet2_2025", "water"),
    ("cpcm", None), ("cpcm", "water"),
])
def test_2cet_fragment_in_cuby(model, solvent, tmp_path):
    dataset = "solv_PLFrag547_H_noD_3b"
    if not (CUBY_DIR / f"data/datasets/{dataset.lower()}.yaml").is_file():
        pytest.skip("Solvated PLFrag547 dataset is not installed")
    backend = "mlatom" if model.startswith("AIQM") else "aimnet"
    env_name = "mlatom" if backend == "mlatom" else "aimnet2"
    env_dir = conda_env(env_name)
    if env_dir is None:
        pytest.skip(f"Conda environment {env_name} is not installed")
    env_extra = {}
    if backend == "mlatom":
        source = HOME / "bin/aitomic_pkg"
        dispersion = env_dir / "bin/dftd4"
        dispersion_key = "dftd4bin"
        if model == "AIQM3":
            dispersion = Path(os.environ.get("dftd3bin", HOME / "bin/simple-dftd3-1.2.1/bin/s-dftd3"))
            dispersion_key = "dftd3bin"
        if not source.is_dir() or not dispersion.is_file():
            pytest.skip(f"Aitomic or {dispersion} is unavailable")
        env_extra = {dispersion_key: str(dispersion), "PYTHONPATH": str(source)}
    elif model == "cpcm":
        checkpoint = os.environ.get("MLIP_AIMNET_CPCM_MODEL")
        if not checkpoint or not Path(checkpoint).is_file():
            pytest.skip("Set MLIP_AIMNET_CPCM_MODEL to the published checkpoint")
        model = str(Path(checkpoint).resolve())
    elif solvent:
        check = subprocess.run([str(env_dir / "bin/python"), "-c", "import anysolv"], capture_output=True)
        if check.returncode:
            pytest.skip("AnySolv is unavailable in the AIMNet environment")

    jobs = fragment_jobs()
    repo = Path(__file__).resolve().parents[1]
    env = os.environ | env_extra
    env["PATH"] = f"{env_dir / 'bin'}{os.pathsep}{env['PATH']}"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(repo), env.get("PYTHONPATH"))))
    direct = subprocess.run(
        [str(env_dir / "bin/python"), "-c", """
import json
import sys
from mlip_worker_server import build_worker

model, backend, solvent, jobs = json.load(sys.stdin)
worker = build_worker(backend, model, "cpu", False, 1, None, "auto", solvent)
worker.load()
print(json.dumps([worker.calculate(xyz, True, charge) for xyz, charge in jobs]))
"""],
        input=json.dumps([model, backend, solvent, jobs]),
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=180,
    )
    assert direct.returncode == 0, direct.stdout + direct.stderr
    results = json.loads(direct.stdout.splitlines()[-1])
    for (xyz, _), result in zip(jobs, results, strict=True):
        assert math.isfinite(result["energy"])
        assert len(result["forces"]) == int(xyz.splitlines()[0])
        assert all(len(row) == 3 and all(map(math.isfinite, row)) for row in result["forces"])
    expected = results[0]["energy"] - results[1]["energy"] - results[2]["energy"]

    yaml_solvent = f"mlip_solvent: {solvent}" if solvent else ""
    output = run_cuby(f"""\
job: dataset
dataset: {dataset}
dataset_select_name: "^29 2CET_04_gln$"
dataset_print: [table]
interface: mlip
method: mlip
mlip_backend: {backend}
mlip_model: {model}
mlip_device: cpu
mlip_cpu_threads: 1
{yaml_solvent}
""", env_name, tmp_path, env_extra=env_extra)
    interaction = table_energy(output, "29 2CET_04_gln")
    print(f"{Path(model).name} {solvent or 'default'}: {interaction:.3f} kcal/mol")
    assert interaction == pytest.approx(expected, abs=0.005, rel=0)
