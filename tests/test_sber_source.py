import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from run_sber import (
    ARCHIVE_SHA256, REVISION, TRANSACTION_FILE_COUNT, TRANSACTION_MANIFEST,
    file_digest, verify_transaction_files,
)


class SourceManifestTest(unittest.TestCase):
    def setUp(self):
        workdir = TemporaryDirectory()
        self.addCleanup(workdir.cleanup)
        self.root = Path(workdir.name)
        self.manifest_path = self.root / TRANSACTION_MANIFEST
        transaction_files = {}
        for i in range(TRANSACTION_FILE_COUNT):
            path = self.root / f"fold={i % 5}" / f"part-{i}.parquet"
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"fixture bytes")
            transaction_files[path.relative_to(self.root).as_posix()] = file_digest(path)
        self.manifest = {
            "revision": REVISION, "archive_sha256": ARCHIVE_SHA256,
            "files": transaction_files,
        }
        self.write_manifest()

    def write_manifest(self):
        self.manifest_path.write_text(json.dumps(self.manifest), encoding="utf-8")

    def test_exact_recorded_extractor_output(self):
        self.assertEqual(len(verify_transaction_files(self.root)), TRANSACTION_FILE_COUNT)

    def test_missing_manifest_and_wrong_revision(self):
        self.manifest_path.unlink()
        with self.assertRaisesRegex(ValueError, "extract_sber"):
            verify_transaction_files(self.root)
        self.manifest["revision"] = "other"
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "archive revision"):
            verify_transaction_files(self.root)

    def test_changed_transaction_and_extra_transaction(self):
        path = self.root / "fold=0/part-0.parquet"
        path.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "A transaction file does not match"):
            verify_transaction_files(self.root)
        path.write_bytes(b"fixture bytes")
        (self.root / "fold=0/extra.parquet").write_bytes(b"extra")
        with self.assertRaisesRegex(ValueError, "Transaction files do not match"):
            verify_transaction_files(self.root)

    def test_no_traversal_and_no_symlink(self):
        path = self.root / "fold=0/part-0.parquet"
        path.unlink()
        path.symlink_to(self.root / "fold=1/part-1.parquet")
        with self.assertRaisesRegex(ValueError, "A transaction file does not match"):
            verify_transaction_files(self.root)
        self.manifest["files"]["../part-0.parquet"] = self.manifest["files"].pop("fold=0/part-0.parquet")
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "manifest transaction file entries"):
            verify_transaction_files(self.root)
