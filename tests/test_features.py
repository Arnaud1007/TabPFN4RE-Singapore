"""Meaningful temporal and preprocessing checks, using synthetic data only."""

import unittest

import numpy as np
import pandas as pd

from tabpfn4re_hdb.historical_features import HDBStrictPriorFeatureBuilder
from tabpfn4re_hdb.model import FEATURES, _prepare_frames


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.arrays = {
            "registration_year": np.full(6, 2022),
            "registration_month": np.array([1, 2, 3, 3, 4, 5]),
            "role": np.array([0, 0, 2, 2, 2, 2]),
            "resale_price_sgd": np.array([100., 120., 9999., 8888., 7777., 6666.]),
            "floor_area_sqm": np.full(6, 10.),
            "building_token": np.array([b"same-building"] * 6),
            "row_token": np.array([b"a", b"b", b"c", b"d", b"e", b"f"]),
            "town": np.zeros(6, dtype=int), "flat_type": np.ones(6, dtype=int),
            "building_age_months": np.arange(6) + 100,
            "remaining_lease_months": 1000 - np.arange(6),
        }
        self.rpi = {year * 4 + q: 100. for year in range(2019, 2024) for q in range(4)}

    def test_same_month_and_future_labels_cannot_change_query_features(self):
        first, audit = HDBStrictPriorFeatureBuilder(self.arrays, rpi_series=self.rpi).transform(np.array([2]))
        changed = {key: value.copy() for key, value in self.arrays.items()}
        changed["resale_price_sgd"][2:] *= 100
        second, _ = HDBStrictPriorFeatureBuilder(changed, rpi_series=self.rpi).transform(np.array([2]))
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(first["prior_building_unit_price_median_sgd_sqm"].iloc[0], 11.)
        self.assertLess(audit["maximum_history_month_minus_query_month"], 0)

    def test_earlier_month_labels_do_enter_rolling_history(self):
        before, _ = HDBStrictPriorFeatureBuilder(self.arrays, rpi_series=self.rpi).transform(np.array([2]))
        changed = {key: value.copy() for key, value in self.arrays.items()}
        changed["resale_price_sgd"][0] = 1000.
        after, _ = HDBStrictPriorFeatureBuilder(changed, rpi_series=self.rpi).transform(np.array([2]))
        self.assertNotEqual(before["prior_building_unit_price_median_sgd_sqm"].iloc[0], after["prior_building_unit_price_median_sgd_sqm"].iloc[0])

    def test_unseen_query_category_does_not_expand_training_categories(self):
        train = pd.DataFrame({name: [1., 2., 3.] for name in FEATURES})
        for name in ("town", "building_token", "flat_model"):
            train[name] = ["known", "known", "other"]
        query = train.iloc[:1].copy()
        query["town"] = "unseen"
        prepared_train, prepared_query = _prepare_frames(train, query)
        self.assertNotIn("unseen", prepared_train["town"].cat.categories)
        self.assertTrue(prepared_query["town"].isna().iloc[0])


if __name__ == "__main__":
    unittest.main()
