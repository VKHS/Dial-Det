import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np

from dialdet.artifacts import _digest, write_run_manifest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "audit_run.py"
ARCHIVE = ROOT / "validation" / "reference_runs" / "example_runs.zip"


def audit(root):
    report = Path(root).parent / f"{Path(root).name}_report.json"
    environment = dict(os.environ, PYTHONPATH=str(ROOT))
    result = subprocess.run([sys.executable, str(SCRIPT), "--root", str(root), "--report", str(report)],
                            capture_output=True, text=True, env=environment)
    return result.returncode, json.loads(report.read_text())


def failures(document):
    return [row for row in document["findings"] if row["level"] == "FAIL"]


class AuditRunTest(unittest.TestCase):
    def test_reference_runs_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "runs"
            with zipfile.ZipFile(ARCHIVE) as archive:
                archive.extractall(folder)
            code, report = audit(folder)
            self.assertEqual(code, 0, failures(report))
            checks = {row["check"] for row in report["findings"] if row["level"] == "PASS"}
            self.assertTrue({"stage record", "role set", "certificates", "digest plausibility"} <= checks)

    def test_changed_result_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "runs"
            with zipfile.ZipFile(ARCHIVE) as archive:
                archive.extractall(folder)
            target = folder / "smoke_numeric" / "SMOKE_REPORT.json"
            document = json.loads(target.read_text())
            document["analytical_certificates_checked"] += 1
            target.write_text(json.dumps(document))
            code, report = audit(folder)
            self.assertEqual(code, 1)
            self.assertTrue(any("SMOKE_REPORT.json" in row["detail"] for row in failures(report)))

    def test_digest_rule(self):
        spec = importlib.util.spec_from_file_location("audit_run_module", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertTrue(module.patterned("0123456789abcdef" * 4))
        self.assertTrue(module.patterned("ab" * 32))
        rng = np.random.default_rng(3)
        flagged = [value for value in (hashlib.sha256(rng.bytes(32)).hexdigest() for _ in range(20000))
                   if module.patterned(value)]
        self.assertEqual(flagged, [])

    def test_stage_order_follows_the_files_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "runs"
            producer = root / "roles"
            producer.mkdir(parents=True)
            (producer / "fold_0.json").write_text(json.dumps({"records": [1, 2, 3]}))
            write_run_manifest(producer, "apply-roles", {"output": str(producer)})
            consumer = root / "fold_0"
            consumer.mkdir()
            (consumer / "PIPELINE.json").write_text("{}")
            write_run_manifest(consumer, "pipeline", {"output": str(consumer)},
                               inputs={"manifest": producer / "fold_0.json"})
            code, report = audit(root)
            self.assertEqual(code, 0, failures(report))
            self.assertTrue(any(row["check"] == "stage order" and row["level"] == "PASS" for row in report["findings"]))
            record = json.loads((consumer / "RUN_MANIFEST.json").read_text())
            earlier = dt.datetime.fromisoformat(json.loads((producer / "RUN_MANIFEST.json").read_text())["completed_utc"])
            record["completed_utc"] = (earlier - dt.timedelta(hours=1)).isoformat()
            record["run_sha256"] = _digest({key: value for key, value in record.items() if key != "run_sha256"})
            (consumer / "RUN_MANIFEST.json").write_text(json.dumps(record))
            status = json.loads((consumer / "RUN_STATUS.json").read_text())
            status["run_sha256"] = record["run_sha256"]
            (consumer / "RUN_STATUS.json").write_text(json.dumps(status))
            code, report = audit(root)
            self.assertEqual(code, 1)
            self.assertTrue(any(row["check"] == "stage order" for row in failures(report)))


if __name__ == "__main__":
    unittest.main()
