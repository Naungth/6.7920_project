import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "cluster"))
import run_local  # noqa: E402


def test_parses_every_job_of_the_sweep():
    lines = subprocess.check_output(["bash", "cluster/sweep.sh"], cwd=ROOT, text=True).splitlines()
    jobs = [j for line in lines for j in run_local.parse(line)]
    assert len(jobs) == 5 * len(lines) and len({j[:2] for j in jobs}) == len(jobs)
    assert (3, "res_delay2", "--bc runs/bc.pt --delay 2", "cluster/train.sbatch") in jobs


def test_skips_finished_runs_and_reports_failures(tmp_path):
    (tmp_path / "job.sh").write_text('[ "$NAME" = bad ] && exit 1; echo "{}" > "results/${NAME}_s$SLURM_ARRAY_TASK_ID.json"')
    (tmp_path / "results").mkdir()
    (tmp_path / "results/good_s1.json").write_text("{}")
    (tmp_path / "results/good_s2.json").write_text("{trunc")  # killed mid-write
    lines = 'NAME=good FLAGS="" sbatch --array=1-2 job.sh\nNAME=bad FLAGS="" sbatch --array=1 job.sh\n'
    out = subprocess.run([sys.executable, ROOT / "cluster/run_local.py", "--jobs", "2"], cwd=tmp_path, input=lines,
                         text=True, capture_output=True)
    assert "3 runs, 1 already finished" in out.stdout and "good_s2 done" in out.stdout
    assert out.returncode == 1 and "bad_s1" in out.stderr and "good" not in out.stderr
