import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from preprocess import FEATURE_COLS, get_features
from task1 import CLASSES, group_splits, make_submission, posterior_errors, UNIFORM_CHANNEL
from evaluate import read_submission, summarize

class ValidationTests(unittest.TestCase):
    def test_features(self):
        frame = pd.DataFrame(np.zeros((2, 160)), columns=FEATURE_COLS)
        self.assertEqual(get_features(frame).shape, (2, 160))
        frame.loc[0, FEATURE_COLS[0]] = np.nan
        with self.assertRaises(ValueError):
            get_features(frame)

    def test_group_splits(self):
        y = np.tile(CLASSES, 12)
        groups = np.repeat(np.arange(12), 6)
        x = np.zeros((len(y), 1))
        splits = list(group_splits(StratifiedGroupKFold(n_splits=5), x, y, groups))
        held = np.concatenate([b for _, b in splits])
        np.testing.assert_array_equal(np.sort(held), np.arange(len(y)))
        for a, b in splits:
            self.assertFalse(set(groups[a]) & set(groups[b]))

    def test_probability_range(self):
        clean = np.array([[.5, .1, .1, .1, .1, .1]])
        scores = posterior_errors(clean, UNIFORM_CHANNEL)
        self.assertTrue(((scores >= 0) & (scores <= 1)).all())
        self.assertLess(scores[0, 0], scores[0, 1])

    def test_template_alignment(self):
        train = pd.DataFrame({"sample_id": ["a", "b", "c"]})
        template = pd.DataFrame({"sample_id": ["c", "a", "b"], "noise_probability": 0.0})
        scores = make_submission(train, template, np.array([.1, .2, .3]))
        np.testing.assert_allclose(scores.noise_probability, [.3, .1, .2])
        with self.assertRaises(ValueError):
            make_submission(train, template, np.array([-.1, .2, .3]))

    def test_submission_audit(self):
        with tempfile.TemporaryDirectory() as name:
            template, pred = Path(name) / "template.csv", Path(name) / "pred.csv"
            template.write_text("sample_id,predicted_label\na,0\nb,0\n")
            pred.write_text("sample_id,predicted_label\na,1\nb,5\n")
            self.assertEqual(read_submission(pred, template, "predicted_label")[0], ["a", "b"])
            pred.write_text("sample_id,predicted_label\nb,1\na,5\n")
            with self.assertRaises(ValueError):
                read_submission(pred, template, "predicted_label")
            pred.write_text("sample_id,predicted_label\na,6\nb,5\n")
            with self.assertRaises(ValueError):
                read_submission(pred, template, "predicted_label")
    def test_metrics(self):
        self.assertEqual(summarize(CLASSES, CLASSES)["Macro_F1"], 1.0)

if __name__ == "__main__":
    unittest.main()
