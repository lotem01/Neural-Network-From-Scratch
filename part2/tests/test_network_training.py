"""Integration checks on the four XOR examples, with no external data."""

import unittest

import numpy as np

from part2.network import Network
from shared.optimizer import minimize


class NetworkTrainingTests(unittest.TestCase):
    def test_standard_and_residual_networks_learn_xor(self):
        features = np.array([[-1., -1., 1., 1.], [-1., 1., -1., 1.]])
        targets = np.eye(2)[:, [0, 1, 1, 0]]
        models = {
            "standard": Network(2, (4, 4), 2),
            "residual": Network(2, (4,), 2, residual_widths=(4,)),
        }
        for name, model in models.items():
            initial = model.initialize(seed=42)
            for method, rate in (("adam", 0.05), ("sgd", 0.3)):
                with self.subTest(model=name, optimizer=method):
                    theta, losses = minimize(
                        model.loss_and_gradient, initial, features, targets,
                        method=method, learning_rate=rate, epochs=150, batch_size=4, seed=42
                    )
                    self.assertTrue(np.isfinite(losses).all())
                    self.assertLess(losses[-1], 0.05 * losses[0])
                    self.assertEqual(model.accuracy(theta, features, targets), 1.0)
                    initial_layers, _ = model.unpack(initial)
                    trained_layers, _ = model.unpack(theta)
                    self.assertFalse(np.array_equal(trained_layers[0][0], initial_layers[0][0]))

    def test_seeded_minibatches_are_reproducible(self):
        rng = np.random.default_rng(8)
        features = rng.normal(size=(2, 7))
        targets = np.eye(3)[:, [0, 1, 2, 0, 2, 1, 1]]
        model = Network(2, (5,), 3, residual_widths=(3, 4))
        initial = model.initialize()
        runs = [minimize(model.loss_and_gradient, initial, features, targets,
                         batch_size=3, epochs=5, seed=17) for _ in range(2)]
        for a, b in zip(*runs):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(initial, model.initialize())
