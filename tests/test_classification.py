import unittest

import numpy as np

from experiments.softmax_classification import accuracy, run_trial
from softmax import add_bias


class ClassificationTests(unittest.TestCase):
    def test_accuracy_compares_predictions_with_label_columns(self):
        weights = np.array([[1.0, -1.0]])
        features = np.array([[2.0, -3.0, -1.0]])
        labels = np.array([[1, 0, 1], [0, 1, 0]])
        self.assertAlmostEqual(accuracy(weights, features, labels), 2 / 3)

    def test_selected_weights_match_best_recorded_epoch(self):
        features = add_bias(np.array([[-2.0, -1.0, 1.0, 2.0]]))
        targets = np.array([[1, 1, 0, 0], [0, 0, 1, 1]])
        history, weights, epoch = run_trial(features, targets, features, targets, 0.05, 3)
        self.assertAlmostEqual(accuracy(weights, features, targets), history[epoch, 4])
        self.assertEqual(history[epoch, 4], max(history[:, 4]))
        self.assertEqual(history.shape[1], 5)


if __name__ == "__main__":
    unittest.main()
