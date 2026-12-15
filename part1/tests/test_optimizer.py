import unittest

import numpy as np

from part1.experiments.least_squares_adam import least_squares
from shared.optimizer import Adam, halving_rate, minimize
from shared.softmax import add_bias, loss_and_gradient


class OptimizerChoiceTests(unittest.TestCase):
    def test_sgd_uses_the_raw_gradient_and_scheduled_rate(self):
        # Prediction is the weight itself. With target zero the gradient equals the weight.
        weights, losses = minimize(least_squares, [[2.0]], np.ones((1, 1)), np.zeros((1, 1)),
                                   method="sgd", epochs=2,
                                   learning_rate_schedule=lambda epoch: 0.5 / epoch)
        np.testing.assert_allclose(weights, [[0.75]])
        np.testing.assert_allclose(losses, [2.0, 0.5, 0.28125])

    def test_adam_uses_requested_epsilon(self):
        # On the first step the corrected gradient and its RMS both equal 0.1.
        weights, _ = minimize(least_squares, [[0.1]], np.ones((1, 1)), np.zeros((1, 1)),
                              learning_rate=0.01, epsilon=0.3, epochs=1)
        np.testing.assert_allclose(weights, [[0.0975]])


class AdamTests(unittest.TestCase):
    def test_halving_rate_changes_at_each_tenth_epoch_boundary(self):
        self.assertAlmostEqual(halving_rate(0.01, 1), 0.01)
        self.assertAlmostEqual(halving_rate(0.01, 10), 0.01)
        self.assertAlmostEqual(halving_rate(0.01, 11), 0.005)
        self.assertAlmostEqual(halving_rate(0.01, 20), 0.005)
        self.assertAlmostEqual(halving_rate(0.01, 21), 0.0025)

    def test_bias_corrected_updates(self):
        weights = np.array([1.0])
        adam = Adam(weights, learning_rate=0.1, beta1=0.9, beta2=0.999, epsilon=0.0)
        weights = adam.step(weights, np.array([2.0]))
        np.testing.assert_allclose(weights, [0.9])
        weights = adam.step(weights, np.array([-1.0]))
        expected_first = (0.9 * 0.2 - 0.1) / (1 - 0.9**2)
        expected_second = (0.999 * 0.004 + 0.001) / (1 - 0.999**2)
        np.testing.assert_allclose(weights, [0.9 - 0.1 * expected_first / np.sqrt(expected_second)])

    def test_least_squares_converges_and_is_reproducible(self):
        rng = np.random.default_rng(4)
        features = rng.normal(size=(3, 101))
        targets = np.array([[2.0, -1.0, 0.5]]) @ features
        initial = np.zeros((3, 1))
        args = (least_squares, initial, features, targets)
        weights, losses = minimize(*args, batch_size=16, epochs=120, seed=5, epsilon=1e-8)
        repeated_weights, repeated_losses = minimize(*args, batch_size=16, epochs=120, seed=5, epsilon=1e-8)
        np.testing.assert_allclose(weights, [[2.0], [-1.0], [0.5]], atol=1e-4)
        np.testing.assert_array_equal(weights, repeated_weights)
        np.testing.assert_array_equal(losses, repeated_losses)
        np.testing.assert_array_equal(initial, np.zeros((3, 1)))
        self.assertEqual(len(losses), 121)

    def test_softmax_objective_can_be_optimized(self):
        features = add_bias(np.array([[-2.0, -1.0, 1.0, 2.0]]))
        targets = np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
        _, losses = minimize(loss_and_gradient, np.zeros((2, 2)), features, targets,
                             learning_rate=0.05, batch_size=3, epochs=40)
        self.assertLess(losses[-1], losses[0] * 0.2)

    def test_each_sample_including_last_partial_batch_is_used(self):
        seen = []

        def objective(weights, features, targets):
            if features.shape[1] < 5:
                seen.extend(features[0].tolist())
            return 0.0, np.zeros_like(weights)

        minimize(objective, np.zeros((1, 1)), np.arange(5).reshape(1, 5),
                 np.zeros((1, 5)), batch_size=2, epochs=1)
        self.assertEqual(sorted(seen), list(range(5)))

    def test_epoch_callback_can_stop_training(self):
        calls = []

        def record(epoch, weights, loss):
            calls.append((epoch, loss))
            return epoch == 2

        features = np.array([[1.0, 2.0]])
        targets = np.array([[2.0, 4.0]])
        _, losses = minimize(least_squares, np.zeros((1, 1)), features, targets,
                             batch_size=1, epochs=10, on_epoch=record)
        self.assertEqual([epoch for epoch, _ in calls], [0, 1, 2])
        np.testing.assert_allclose([loss for _, loss in calls], losses)

    def test_learning_rate_schedule_changes_each_epoch(self):
        calls = []

        def schedule(epoch):
            calls.append(epoch)
            return 0.1 if epoch == 1 else 0.0

        features = np.array([[1.0]])
        targets = np.array([[2.0]])
        weights, losses = minimize(least_squares, np.zeros((1, 1)), features, targets,
                                   batch_size=1, epochs=2, learning_rate_schedule=schedule)
        self.assertEqual(calls, [1, 2])
        # The first gradient is -2. Adam's default denominator is 2 + 0.1.
        self.assertAlmostEqual(weights[0, 0], 0.1 * 2 / (2 + 0.1), places=7)
        self.assertAlmostEqual(losses[1], losses[2])


if __name__ == "__main__":
    unittest.main()
