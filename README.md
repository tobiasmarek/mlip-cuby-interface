# Unified MLIP Interface

This directory provides a **unified Cuby4 interface for multiple MLIP backends** using a persistent worker process. Working [Cuby4](http://cuby4.molecular.cz/) software is required.

> [!NOTE]  
> This repository is under active development.
> Look into [`tldr.md`](tldr.md)

## Usage

```bash
cd $CUBY_DIR/interfaces/
git clone git@github.com:tobiasmarek/mlip-cuby-interface.git mlip # clone as `mlip`
conda env create -f mlip/envs/fairchem.yaml # e.g. for UMA models
conda activate fairchem
cuby4 /path/to/your/template.yaml # with `interface: mlip`
```

Example of `template.yaml`:
```yaml
# conda activate fairchem
job: dataset
dataset: PLA15

interface: mlip
method: mlip
mlip_backend: fairchem
mlip_model: uma-s-1p2
mlip_device: cpu
mlip_cpu_threads: 8
# more within `keywords.yaml`
```

## Supported backends

| Backend  | Models tested          | Status                       |
|----------|------------------------|------------------------------|
| amp      | AMP-BMS                | :warning: capped H-H failure |
| aimnet   | AIMNet2 models         | :white_check_mark: working   |
| fairchem | UMA models             | :white_check_mark: working   |
| fennol   | FeNNix-BIO1 models     | :white_check_mark: working   |
| mace     | MACE-POLAR-1 models    | :white_check_mark: working   |
| mlatom   | AIQM2, AIQM3           | :white_check_mark: working   |
| nequip   | NequIP, Allegro models | :white_check_mark: working   |
| orbital  | Orb-v3, OrbMol-v2      | :white_check_mark: working   |
| so3lr    | SO3LR, SO3LR Tauri     | :white_check_mark: working   |
| torchmd  | PM6-ML                 | :white_check_mark: working   |
| ubio     | UBio-MolFM             | :white_check_mark: working   |

## PLA15 interaction protocols

These three jobs use the same MLIP worker settings; choose the interaction definition with the dataset and protocol:

```yaml
# E3 = E(PL) - E(P) - E(L), `job: interaction` by default
job: dataset
dataset: PLA15
interface: mlip
method: mlip
mlip_backend: so3lr
mlip_model: so3lr
```

```yaml
# Ordinary E2 = E(PL) - E(P + displaced L), total charge only
job: dataset
dataset: PLA15
calculation_overwrite:
  job: interaction_displace
  int_displace_dist: 1000          # Angstrom; default 1000
interface: mlip
method: mlip
mlip_backend: so3lr
mlip_model: so3lr
```

## Implicit solvent

| `mlip_backend` | `mlip_model` | `mlip_solvent` | Requirements |
|----------------|--------------|----------------|--------------|
| `mlatom` | `AIQM2` | `water` | DFT-D4 executable via `dftd4bin` |
| `mlatom` | `AIQM3` | `water` | simple-dftd3 executable via `dftd3bin` |
| `aimnet` | Path to [`b973c_cpcm_ens_f.jpt`](https://github.com/isayevlab/ligand-strain-aimnet2/tree/main/models) | `water` (default) | AIMNet environment |
| `aimnet` | `aimnet2_2025` | `water` | `anysolv==0.1.0` in the AIMNet environment |


## Files

- `mlip.rb` – main Ruby interface
- `mlip_workers.py` – definitions of MLIP backends
- `mlip_worker_server.py` – persistent Python worker server
- `mlip_bridge_client.py` – bridge between Ruby and the worker transport
- `mlip_client.py` – Python transport client used by the bridge
- `keywords.yaml` – interface keywords

## How it works

The model is loaded once and kept alive in a Python worker process.

Ruby (`mlip.rb`) acts only as a manager:

1. Start worker server.
2. Start bridge process.
3. Send structures for repeated calculations.
4. Read results and convert them to Cuby `Results`.
5. Shut everything down cleanly.

## Adding a new backend

1. In [`mlip_workers.py`](mlip_workers.py), define a concrete subclass of `MLIPWorker`. PyTorch-based workers should inherit from `TorchBackedMLIPWorker`.

2. Name the class `<Backend>Worker` or `<Backend>NetWorker`. The server discovers concrete worker classes automatically and derives the lowercase backend name from the class name.

3. Implement `load`, which loads the model and prepares it for inference, and `calculate`, which accepts an XYZ string, a gradients flag, and a charge and returns a dictionary containing `energy` and optionally `forces`.

4. For PyTorch-based workers, use `setup_torch_runtime` from `TorchBackedMLIPWorker` to configure the device and resource limits.

5. Return energies in *kcal/mol* and forces in *kcal/mol/Å*. Use `ase.units` for unit conversions when needed.

6. Add the derived backend name to [`keywords.yaml`](keywords.yaml). No import or registry change in `mlip_worker_server.py` is required.

## Integration tests

Run `pytest tests/`. The tests launch Cuby4 in local Conda environments,
evaluate the A24 water dimer with each worker, exercise small S66, PLA15, and
PLFrag547 inputs, and compare HTTP and ZMQ interaction energies for three S66
dimers. The Cuby inputs are embedded in `test_interaction_energy.py` and
`test_dataset_and_transport.py`; `test_precision.py` checks precision
validation and model-loading arguments. `test_solvent.py` checks the solvated
2CET fragment. Set `MLIP_AIMNET_CPCM_MODEL` to the published checkpoint path
and make AnySolv available in `aimnet2` to run both AIMNet solvent cases.
Cases without the required environment or model file skip.
