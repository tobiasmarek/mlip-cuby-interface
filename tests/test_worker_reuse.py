"""Compare persistent and cold MLIP workers on ten water single points."""

import json
import math
import os
import subprocess

import pytest

from tests._cuby import CUBY_DIR, HOME, conda_env


MACE_MODEL = HOME / "Documents/Projects/Rezac/mace-off-0.2/mace_off23/MACE-OFF23_small.model"

RUBY_BENCHMARK = """
require "classes/cuby"
require "json"

Cuby.application do
  Cuby.load_framework
  Cuby.configure(Settings.from_commandline(ARGV, true))
  timings = {}
  %w[reuse reload].each do |mode|
    started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    calculations = 10.times.map do |index|
      settings = Settings.from_commandline(ARGV, true)
      # Vary one O-H distance so the ASE calculator evaluates each geometry.
      settings[:geometry] = "O 0.000 0.000 0.000\\nH #{0.95 + 0.005 * index} 0.000 0.000\\nH -0.240 0.930 0.000"
      job = Job.new("#{mode}_#{index}", settings)
      job.prepare
      job.run
      energy = job.results.energy
      worker_id = InterfaceMlip.class_variable_get(:@@mlip_worker_id)
      job.cleanup
      InterfaceMlip.final_cleanup if mode == "reload"
      [worker_id, energy]
    end
    InterfaceMlip.final_cleanup
    elapsed = Process.clock_gettime(Process::CLOCK_MONOTONIC) - started
    timings[mode] = {seconds: elapsed, calculations: calculations}
  end
  puts "WORKER_TIMINGS #{timings.to_json}"
end
"""


def test_persistent_mlip_worker_is_faster_than_reloading(tmp_path):
    mace_env = conda_env("mace")
    if mace_env is None:
        pytest.skip("Conda environment mace is not installed")
    if not MACE_MODEL.is_file():
        pytest.skip(f"MACE model file is not installed: {MACE_MODEL}")
    if not (CUBY_DIR / "classes/cuby.rb").is_file():
        pytest.skip("Cuby4 is not installed")

    input_file = tmp_path / "input.yaml"
    input_file.write_text(f"""\
job: energy
interface: mlip
method: mlip
mlip_backend: mace
mlip_model: {MACE_MODEL}
mlip_device: cpu
mlip_server: http
mlip_cpu_threads: 1
""")
    env = os.environ | {
        "PATH": f"{mace_env / 'bin'}{os.pathsep}{os.environ['PATH']}",
        "CONDA_PREFIX": str(mace_env),
        "CONDA_DEFAULT_ENV": "mace",
        "CUBY_DIR": str(CUBY_DIR),
    }
    result = subprocess.run(
        ["ruby", "-I", str(CUBY_DIR), "-e", RUBY_BENCHMARK, str(input_file)],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output[-6000:]
    prefix = "WORKER_TIMINGS "
    report = next((line for line in result.stdout.splitlines() if line.startswith(prefix)), "")
    assert report, output[-6000:]
    timings = json.loads(report.removeprefix(prefix))

    reuse_pids, reuse_energies = zip(*timings["reuse"]["calculations"])
    reload_pids, reload_energies = zip(*timings["reload"]["calculations"])
    assert len(reuse_pids) == len(reload_pids) == 10
    assert None not in (*reuse_pids, *reload_pids)
    assert len(set(reuse_pids)) == 1
    assert len(set(reload_pids)) == 10
    assert all(map(math.isfinite, (*reuse_energies, *reload_energies)))
    assert reuse_energies == pytest.approx(reload_energies, abs=1e-5, rel=0)

    reuse_seconds = timings["reuse"]["seconds"]
    reload_seconds = timings["reload"]["seconds"]
    summary = f"Ten MACE single points: reuse {reuse_seconds:.2f} s, reload {reload_seconds:.2f} s"
    print(summary)
    assert reuse_seconds < reload_seconds, summary
