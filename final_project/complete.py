"""Once the active training process releases its lock, finish local analysis."""

import fcntl
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "final_project"
RUN = PROJECT / "runs/condition_means"


def run(*args, cwd=ROOT):
    subprocess.run(args, cwd=cwd, check=True)


def main():
    print("Waiting for the current trainer to release the run lock.", flush=True)
    with (RUN / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
    # Already-complete jobs are skipped. This also recovers a stopped fit.
    run(sys.executable, "-u", "-m", "final_project.train")
    for name in ("evaluate", "figures", "report_values", "package_release"):
        run(sys.executable, "-u", "-m", f"final_project.{name}")
    print("Building the local report for review.", flush=True)
    run("tectonic", "-X", "compile", "Final_Report.tex", cwd=PROJECT / "report")
    print("Local results, report, and release archives are complete.", flush=True)


if __name__ == "__main__":
    main()
