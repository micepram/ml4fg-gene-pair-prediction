"""Package the exact inputs and predictions required to verify the report."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "final_project"
RUN = PROJECT / "runs/condition_means"
RELEASE = PROJECT / "release"


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pack(path, files):
    path.parent.mkdir(parents=True, exist_ok=True)
    entries = [{"path": str(p.relative_to(ROOT)), "sha256": digest(p), "bytes": p.stat().st_size}
               for p in files]
    with NamedTemporaryFile(dir=path.parent, suffix=".zip", delete=False) as temp:
        scratch = Path(temp.name)
    try:
        with ZipFile(scratch, "w") as z:
            for p, info in zip(files, entries):
                z.write(p, info["path"], compress_type=ZIP_STORED if p.suffix == ".npz" else ZIP_DEFLATED)
            z.writestr("RELEASE_MANIFEST.json", json.dumps(entries, indent=2))
        with ZipFile(scratch) as z:
            assert z.testzip() is None
            assert len(z.namelist()) == len(entries) + 1
            for entry in entries:
                with z.open(entry["path"]) as stream:
                    assert hashlib.file_digest(stream, "sha256").hexdigest() == entry["sha256"]
        scratch.replace(path)
    finally:
        scratch.unlink(missing_ok=True)
    print(f"Verified {path.name} ({path.stat().st_size / 2**20:.1f} MiB)", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs-only", action="store_true")
    args = p.parse_args()
    cache = PROJECT / "cache"
    docs = [PROJECT / "README.md", PROJECT / "data.py", ROOT / "interim/src/prepare_data.py",
            ROOT / "interim/src/download_data.py", ROOT / "gpu/prepare.py"]
    pack(RELEASE / "Norman_Processed_Inputs.zip",
         [cache / x for x in ("prepared.npz", "manifest.json", "splits.json")] + docs)
    if not args.inputs_only:
        plan = RUN / "protocol.json"
        jobs = json.loads(plan.read_text())["jobs"]
        outputs = [RUN / f"{j['prior']}_{j['aggregation']}_s{j['split']}_r{j['seed']}" / filename
                   for j in jobs for filename in ("fit.json", "test.npz", "validation.npz")]
        assert len(outputs) == 180
        pack(RELEASE / "Norman_Final_Predictions.zip",
             [plan] + outputs + sorted((PROJECT / "results").glob("*.csv")))


if __name__ == "__main__":
    main()
