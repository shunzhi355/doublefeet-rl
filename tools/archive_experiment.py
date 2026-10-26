"""Hash and preserve completed experiment evidence; never promotes a candidate."""

import argparse
import io
import json
import tarfile
from pathlib import Path

from tools.train_payload import sha


def extra_checkpoint(run, manifest, checkpoint=None, checksum=None):
    """Preserve explicitly verified post-training weights without changing an error status."""
    if bool(checkpoint) != bool(checksum):
        raise ValueError("Extra checkpoint requires both path and digest")
    if checkpoint is None:
        return None
    path = Path(checkpoint).resolve()
    if (manifest.get("status") != "error" or manifest.get("candidate")
            or not path.is_relative_to(run.resolve()) or path.suffix != ".pt"
            or not path.name.startswith("model_") or sha(path) != checksum):
        raise ValueError("Only explicit matching in-run post-error checkpoint retention is allowed")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--keep-checkpoint", type=Path)
    parser.add_argument("--keep-checkpoint-sha256")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    run = args.run.resolve()
    if run.parent != root / "outputs":
        parser.error("Only an explicit direct child of this worktree's outputs is allowed")
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest["status"] not in ("awaiting_analysis", "error"):
        raise ValueError("Do not archive a changing training/evaluation run")
    archive = root / "outputs/archives" / (run.name + ".tar.gz")
    if archive.exists() or archive.with_suffix(".sha256").exists():
        raise FileExistsError("Refusing to overwrite an archive")
    candidate = Path(manifest["candidate"]).resolve() if manifest.get("candidate") else None
    if candidate and (not candidate.is_relative_to(run)
                      or sha(candidate) != manifest["candidate_sha256"]):
        raise ValueError("Candidate outside run or digest mismatch")
    extra = extra_checkpoint(run, manifest, args.keep_checkpoint, args.keep_checkpoint_sha256)
    files = []
    for path in sorted(run.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink in frozen experiment: {path}")
        if not path.is_file() or "__pycache__" in path.parts or ".pytest_cache" in path.parts:
            continue
        if (path.name.startswith("model_") and path.suffix == ".pt"
                and path.resolve() not in (candidate, extra)):
            continue  # retain candidate, all inputs and logs; intermediates remain on workstation
        files.append(path)
    inventory = {str(p.relative_to(run)): {"sha256": sha(p), "bytes": p.stat().st_size}
                 for p in files}
    metadata = {"run": run.name, "source_path": str(run), "files": inventory,
                "candidate_sha256": manifest.get("candidate_sha256"),
                "extra_checkpoint": None if extra is None else {
                    "path": str(extra.relative_to(run)), "sha256": sha(extra),
                    "reason": "Explicitly retained post-error weights; not a promoted candidate"},
                "excluded": "Intermediate model_*.pt (candidate retained), Python/pytest caches",
                "accepted": False, "hardware_qualified": False,
                "note": "Evidence archive only. Original status and failed results are retained."}
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "x:gz") as tar:
        for path in files:
            if sha(path) != inventory[str(path.relative_to(run))]["sha256"]:
                raise ValueError("Experiment changed during archive construction")
            tar.add(path, arcname=str(Path(run.name) / path.relative_to(run)), recursive=False)
        payload = json.dumps(metadata, indent=2).encode()
        info = tarfile.TarInfo(run.name + "/ARCHIVE_INVENTORY.json")
        info.size, info.mode = len(payload), 0o644
        tar.addfile(info, io.BytesIO(payload))
    # Read every archived file back and check byte hashes before producing checksum.
    import hashlib
    with tarfile.open(archive, "r:gz") as tar:
        for name, record in inventory.items():
            content = tar.extractfile(run.name + "/" + name).read()
            if hashlib.sha256(content).hexdigest() != record["sha256"]:
                raise ValueError("Archive read-back verification failed")
    digest = sha(archive)
    archive.with_suffix(".sha256").write_text(digest + "  " + archive.name + "\n", encoding="utf-8")
    print(json.dumps({"path": str(archive), "sha256": digest, "files": len(files),
                      "bytes": archive.stat().st_size, "accepted": False}))


if __name__ == "__main__":
    main()
