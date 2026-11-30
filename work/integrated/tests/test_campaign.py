import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from work.integrated import config, native, study
from work.integrated.tests.test_revision import fixed_runtime


class CampaignInputs(unittest.TestCase):
    def test_v2_schedule_and_historical_calendar(self):
        path = config.ROOT / "work/integrated/configs/check-v2.json"
        opt = config.configuration("E1", path)
        jobs = list(native.jobs(None, "check", opt))
        self.assertEqual([j["case"] for j in jobs], list(range(1000000, 1000032)))
        self.assertEqual(sum(j["spec"]["reconcile_finalize"] for j in jobs), 16)
        self.assertEqual([j["calendar_profile"] for j in jobs if "calendar_profile" in j], [72449])
        rt, _ = fixed_runtime()
        with patch.object(rt.core, "make_case", side_effect=LookupError) as call, self.assertRaises(LookupError):
            native.execute_arm(rt, jobs[0], "A", opt)
        call.assert_called_once_with(72449, "normal")
        with self.assertRaises(ValueError):
            config.configuration("E1", path, role_override="dev")
        with self.assertRaises(ValueError):
            config.read_check_schedule(dict(opt, check_schedule=dict(opt["check_schedule"], sha256="bad")))

    def test_reuse_only_identical_sealed_training_prefix(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            opt = config.configuration("E3", config.ROOT / "work/integrated/configs/collect.json")
            full = dict(opt, pilot_prefix=str(root))
            start, count, seed = config.SPLITS["train"]
            jobs = [dict(case=i, role="train", cluster=i) for i in range(start, start+count)]
            meta = dict(options=dict(opt, pilot=True), expected_scheduled=256, track="E3",
                        source_sha256=study.sources(), native_sources={}, allocation=[start,count,seed])
            study.write(root/"manifest.json", meta)
            def episode(j):
                folder = root / str(j["case"])
                folder.mkdir()
                with gzip.open(folder/"old.json.gz", "wt") as f:
                    json.dump(j,f)
                return dict(j, arms={}, examples=[])
            study.ledger(root, [(j["case"], j) for j in jobs[:256]], episode)
            study.write(root/"summary.json", {"scheduled": 256})
            study.write(root/"COMPLETE.json", {"hashes": {str(f.relative_to(root)): study.sha(f)
                        for f in root.rglob("*") if f.is_file()}})
            saved = study.verified_pilot(root, jobs, full, meta)
            self.assertEqual(set(saved), {j["case"] for j in jobs[:256]})
            self.assertEqual(len(jobs)-len(saved), 1792)
            with self.assertRaises(ValueError):
                study.verified_pilot(root, jobs, dict(full, rule="C"), meta)
            with self.assertRaises(ValueError):
                study.verified_pilot(root, [dict(jobs[0], deadline=9),*jobs[1:]], full, meta)
