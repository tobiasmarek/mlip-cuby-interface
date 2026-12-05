"""Exercise small dataset inputs and compare HTTP with ZMQ."""

import subprocess

import pytest

from tests._cuby import CUBY_DIR, HOME, conda_env, run_cuby, table_energy


AMP_MODEL = HOME / "bin/amp_bms/source/model_weights/MIN_state_dict"
S66_NAMES = ("01 Water ... Water", "02 Water ... MeOH", "03 Water ... MeNH2")


def test_http_and_zmq_agree_on_s66(tmp_path):
    if not (CUBY_DIR / "data/datasets/s66.yaml").is_file():
        pytest.skip("S66 dataset is not installed")
    env_dir = conda_env("aimnet")
    if env_dir is None:
        pytest.skip("Conda environment aimnet is not installed")
    if subprocess.run([str(env_dir / "bin/python3"), "-c", "import zmq"], capture_output=True).returncode:
        pytest.skip("Conda environment aimnet does not have pyzmq")

    energies = {}
    for transport in ("http", "zmq"):
        workdir = tmp_path / transport
        workdir.mkdir()
        input_yaml = f"""\
job: dataset
dataset: S66
dataset_select_name: "^0[1-3] Water"
dataset_print: [table]

interface: mlip
method: mlip
mlip_backend: aimnet
mlip_model: aimnet2_2025
mlip_device: cpu
mlip_server: {transport}
mlip_cpu_threads: 1
"""
        output = run_cuby(input_yaml, "aimnet", workdir)
        assert "Selected 3 out of 66 data set entries" in output, output[-6000:]
        energies[transport] = {name: table_energy(output, name) for name in S66_NAMES}

    # Cuby prints dataset energies to 0.001 kcal/mol.
    for name in S66_NAMES:
        assert energies["http"][name] == pytest.approx(energies["zmq"][name], abs=0.002, rel=0)


@pytest.mark.parametrize(
    "dataset,selection,dataset_size,item_name",
    [
        ("S66", "^01 Water", 66, "01 Water ... Water"),
        ("PLA15", "3PE2$", 15, "14 3PE2"),
    ],
    ids=["amp-s66", "amp-pla15"],
)
def test_amp_dataset_inputs_execute(dataset, selection, dataset_size, item_name, tmp_path):
    if not (CUBY_DIR / f"data/datasets/{dataset.lower()}.yaml").is_file():
        pytest.skip(f"{dataset} dataset is not installed")
    if not AMP_MODEL.is_file():
        pytest.skip(f"AMP model file is not installed: {AMP_MODEL}")

    input_yaml = f"""\
job: dataset
dataset: {dataset}
dataset_select_name: "{selection}"
dataset_print: [table]

interface: mlip
method: mlip
mlip_backend: amp
mlip_model: {AMP_MODEL}
mlip_device: cpu
mlip_cpu_threads: 1
"""
    output = run_cuby(input_yaml, "amp_bms", tmp_path)
    assert f"Selected 1 out of {dataset_size} data set entries" in output, output[-6000:]
    # These examples check execution, not agreement with reference energies.
    table_energy(output, item_name)


def test_so3lr_graph_plfrag_fragment(tmp_path):
    if not (CUBY_DIR / "data/datasets/plfrag547.yaml").is_file():
        pytest.skip("PLFrag547 dataset is not installed")

    input_yaml = """\
job: dataset
dataset: PLFrag547
dataset_select_name: "^01 10GS_01_bbn$"
dataset_print: [table]

interface: mlip
method: mlip
mlip_backend: so3lr
mlip_model: so3lr
mlip_device: cpu
mlip_server: http
mlip_cpu_threads: 2

calculation_overwrite:
  job: interaction_displace_separate_charge
  int_displace_dist: 10000
  int_displace_axis: x
"""
    output = run_cuby(input_yaml, "solar", tmp_path)
    assert "Selected 1 out of 547 data set entries" in output, output[-6000:]
    assert table_energy(output, "01 10GS_01_bbn") == pytest.approx(-2.441, abs=0.002)
