"""Frozen replay inputs cannot silently change or include saved answers."""

import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tabpfn4re_hdb import reproduce

ROOT = Path(__file__).resolve().parents[1]


class ReproductionTests(unittest.TestCase):
    def test_exact_input_roundtrip_and_category_domains(self):
        directory = ROOT / "data/reproduction_2024/model_a"
        manifest = json.loads((directory / "manifest.json").read_text())
        train, query, arrays = reproduce.load_partition(directory, manifest["partitions"][0])
        self.assertEqual(train.shape, (1000, 17))
        self.assertEqual(query.shape, (89, 17))
        self.assertEqual(set(train.index).intersection(query.index), set())
        self.assertFalse(any("prediction" in name for name in arrays))
        for name in train.select_dtypes(include="category").columns:
            self.assertTrue(train[name].cat.categories.equals(query[name].cat.categories))

    def test_evaluation_labels_are_separate_from_predictor_matrices(self):
        directory = ROOT / "data/reproduction_2024/model_a"
        manifest = json.loads((directory / "manifest.json").read_text())
        train, query, arrays = reproduce.load_partition(directory, manifest["partitions"][0])
        train_before, query_before = train.copy(deep=True), query.copy(deep=True)
        arrays["query_actual_sgd"][:] = -999999.
        pd.testing.assert_frame_equal(train, train_before)
        pd.testing.assert_frame_equal(query, query_before)
        self.assertNotIn("query_actual_sgd", query.columns)
        self.assertTrue(np.all(arrays["log_normalized_training_target"] > 0))

    def test_modified_input_is_rejected_before_weights_or_inference(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "model_a"
            shutil.copytree(ROOT / "data/reproduction_2024/model_a", directory)
            manifest = json.loads((directory / "manifest.json").read_text())
            path = directory / manifest["partitions"][0]["file"]
            with path.open("ab") as stream:
                stream.write(b"tampered")
            with patch.object(reproduce, "INPUT_ROOT", root):
                with self.assertRaisesRegex(ValueError, "frozen model input hash differs"):
                    reproduce.run("model_a", root / "absent-checkpoint", root / "result.json", "cpu")


if __name__ == "__main__":
    unittest.main()
