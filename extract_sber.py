#!/usr/bin/env python3
"""Verify the official archive and extract ONLY its transaction Parquet files."""
import argparse
import json
import re
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

from run_sber import ARCHIVE_SHA256, REVISION, TRANSACTION_FILE_COUNT, TRANSACTION_MANIFEST, file_digest

# Explicit dataset relation boundary. The release may use a leading detail root.
FOLD_PATH = re.compile(r"^(?:detail/)?trx/fold=[0-4]/[^/]+\.parquet$")


def extract_trx(archive, dest):
    if file_digest(archive) != ARCHIVE_SHA256:
        raise ValueError("Sber MBD-mini detail.tar.gz SHA-256 mismatch")
    if dest.exists():
        raise FileExistsError("Use a new transaction output directory")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".trx-", dir=dest.parent) as tmp:
        stage = Path(tmp) / "trx"
        stage.mkdir(mode=0o700)
        files = {}
        with tarfile.open(archive, mode="r|gz") as tar:
            for member in tar:
                name = member.name.removeprefix("./")
                if not FOLD_PATH.fullmatch(name):
                    continue
                path = PurePosixPath(name)
                if not member.isfile() or ".." in path.parts or member.size <= 0:
                    raise ValueError("Invalid transaction Parquet member")
                rel = Path(*path.parts[-2:])
                if rel in files:
                    raise ValueError("Repeated transaction Parquet member")
                out = stage / rel
                out.parent.mkdir(exist_ok=True)
                payload = tar.extractfile(member)
                if payload is None:
                    raise ValueError("Unreadable transaction Parquet member")
                with payload, out.open("xb") as f:
                    shutil.copyfileobj(payload, f)
                files[rel] = file_digest(out)
        if (len(files) != TRANSACTION_FILE_COUNT
                or {path.parts[0] for path in files} != {f"fold={f}" for f in range(5)}):
            raise ValueError("Expected publisher transaction files from all five folds")
        (stage / TRANSACTION_MANIFEST).write_text(json.dumps({
            "revision": REVISION, "archive_sha256": ARCHIVE_SHA256,
            "files": {rel.as_posix(): digest for rel, digest in sorted(files.items())},
        }, indent=2) + "\n", encoding="utf-8")
        stage.rename(dest)
        return len(files)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    print(f"Verified Sber archive; extracted {extract_trx(args.archive, args.output)} transaction files")
