import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from work.integrated import config, inference, study
from work.integrated.e0 import sha


class SelectedInputs(unittest.TestCase):
    def test_single_claim_does_not_size_from_sensitivity_assumptions(self):
        registration = dict(primary="B", hypothesis="completion", preserve=True,
                            success="primary", family=["B/completion"])
        options = dict(config.DEFAULTS, operation="power", max_n=128, final=registration)
        with patch("numpy.random.default_rng", side_effect=AssertionError("unexpected power draw")):
            result = inference.power_grid(options)
        self.assertEqual(result["status"], "deferred")
        self.assertIn("scenarios[].cells", result["missing"])
        self.assertIsNone(result["first_qualifying"])

    def test_collection_rejects_missing_rows_and_misassigned_branches(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            opts = dict(config.configuration("E3"), operation="collect", role="dev")
            ids = list(study.population("dev", opts, None))
            meta = dict(options=opts, expected_scheduled=len(ids))
            def result(i):
                item = dict(case=i, role="dev", family=i)
                return json.dumps(dict(case=i, role="dev", cluster=i, examples=[item]))
            with sqlite3.connect(path / "schedule.sqlite") as db:
                db.execute("CREATE TABLE jobs (id TEXT, status TEXT, result TEXT)")
                db.executemany("INSERT INTO jobs VALUES (?, 'done', ?)", [(str(i), result(i)) for i in ids])
                db.commit()
                with patch.object(study, "artifact", return_value=(path, meta)):
                    self.assertEqual(len(study.collected(path)[1]), len(ids))
                    db.execute("UPDATE jobs SET result=? WHERE id=?", (result(ids[1]), str(ids[0])))
                    db.commit()
                    with self.assertRaisesRegex(ValueError, "different schedule"):
                        study.collected(path)
                    db.execute("DELETE FROM jobs WHERE id=?", (str(ids[0]),))
                    db.commit()
                    with self.assertRaisesRegex(ValueError, "Incomplete"):
                        study.collected(path)

    def test_model_and_selection_check_their_original_input_seals(self):
        options=config.configuration("E3")
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            metas={}
            for operation,role in (("fit","train"),("select","dev")):
                source=root/role
                source.mkdir()
                study.write(source/"manifest.json",dict(track="E3",options=dict(operation="collect",role=role),
                                                      expected_scheduled=config.SPLITS[role][1]))
                study.write(source/"COMPLETE.json",dict(hashes={}))
                folder=root/operation
                folder.mkdir()
                study.write(folder/"summary.json",dict(input_manifest=sha(source/"manifest.json"),input_seal=sha(source/"COMPLETE.json")))
                metas[operation]=(folder,dict(options=dict(options,training=str(source),role=role)))
            model=root/"fit/model.json"
            study.write(model,{})
            study.write(root/"select/selection.json",dict(model_sha=sha(model),thresholds={}))
            with patch.object(study,"artifact",side_effect=lambda p,t,op:metas[op]):
                self.assertEqual(study.load_model(options),({},{}))
                (root/"dev/COMPLETE.json").write_text('{"different":true}')
                with self.assertRaises(ValueError):
                    study.load_model(options)
