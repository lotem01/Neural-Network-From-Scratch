import unittest

import numpy as np

from part2.experiments.network_gradient_check import network_checks
from part2.network import Network
from shared import softmax


class SoftmaxInputTests(unittest.TestCase):
    def test_input_gradient_and_part1_interface(self):
        rng = np.random.default_rng(12)
        features = softmax.add_bias(rng.normal(size=(2, 4)))
        weights = rng.normal(size=(3, 3))
        targets = np.eye(3)[:, [2, 0, 1, 2]]
        original_loss, original_dw = softmax.loss_and_gradient(weights, features, targets)
        loss, dw, dx = softmax.loss_and_gradient(
            weights, features, targets, return_input_gradient=True
        )
        self.assertEqual(loss, original_loss)
        np.testing.assert_array_equal(dw, original_dw)
        self.assertEqual(dx.shape, features.shape)
        for index in np.ndindex(features.shape):
            change = np.zeros_like(features)
            change[index] = 1e-5
            plus, _ = softmax.loss_and_gradient(weights, features + change, targets)
            minus, _ = softmax.loss_and_gradient(weights, features - change, targets)
            self.assertAlmostEqual(dx[index], (plus - minus) / 2e-5, places=8)


class NetworkTests(unittest.TestCase):
    def test_layout_initialization_and_round_trip(self):
        model = Network(2, (4,), 2, residual_widths=(4,))
        self.assertEqual(model.parameter_count, 62)
        self.assertEqual(Network(2, (4, 4), 2).parameter_count, 42)
        theta = model.initialize(seed=11)
        np.testing.assert_array_equal(theta, model.initialize(seed=11))
        self.assertFalse(np.array_equal(theta, model.initialize(seed=12)))
        layers, classifier = model.unpack(theta)
        rng = np.random.default_rng(11)
        for layer in layers:
            for weights, bias in zip(layer[::2], layer[1::2]):
                np.testing.assert_array_equal(weights, rng.normal(scale=0.5, size=weights.shape))
                self.assertTrue(np.all(bias == 0))
        self.assertEqual(classifier.shape, (5, 2))
        np.testing.assert_array_equal(classifier[:-1], rng.normal(scale=0.5, size=(4, 2)))
        self.assertTrue(np.all(classifier[-1] == 0))
        # Unique entries make a swapped parameter or bias detectable.
        values = np.arange(model.parameter_count, dtype=float)
        np.testing.assert_array_equal(model.pack(*model.unpack(values)), values)

    def test_no_hidden_layers_matches_part1(self):
        rng = np.random.default_rng(15)
        x = rng.normal(size=(3, 5))
        targets = np.eye(2)[:, [0, 0, 1, 1, 0]]
        weights = rng.normal(size=(4, 2))
        expected_loss, expected_dw = softmax.loss_and_gradient(weights, softmax.add_bias(x), targets)
        model = Network(3, (), 2)
        loss, gradient = model.loss_and_gradient(weights.ravel(), x, targets)
        self.assertEqual(loss, expected_loss)
        np.testing.assert_array_equal(gradient, expected_dw.ravel())

    def test_forward_probabilities_prediction_and_accuracy(self):
        model = Network(2, (3,), 2, residual_widths=(2,))
        theta = model.initialize()
        layers, classifier = model.unpack(theta)
        x = np.array([[1., -2., 0.], [0., 3., -1.]])
        w, b = layers[0]
        w1, b1, w2, b2 = layers[1]
        h = np.tanh(w @ x + b)
        h = h + w2 @ np.tanh(w1 @ h + b1) + b2
        scores = classifier[:-1].T @ h + classifier[-1, :, None]
        expected = np.exp(scores) / np.exp(scores).sum(axis=0)
        np.testing.assert_allclose(model.forward(theta, x), expected)
        labels = scores.argmax(axis=0)
        np.testing.assert_array_equal(model.predict(theta, x), labels)
        labels[0] = 1 - labels[0]
        self.assertEqual(model.accuracy(theta, x, np.eye(2)[:, labels]), 2 / 3)

    def test_all_parameters_against_independent_central_differences(self):
        rng = np.random.default_rng(17)
        for model, samples in [(Network(2, (3, 4), 3), 1),
                               (Network(2, (4,), 3, residual_widths=(3, 2)), 5)]:
            with self.subTest(shapes=model.layer_shapes):
                # Include nonzero biases, unlike the initialization used for the plots.
                theta = rng.normal(scale=0.4, size=model.parameter_count)
                x = rng.normal(size=(2, samples))
                labels = rng.integers(3, size=samples)
                targets = np.eye(3)[:, labels]
                loss, gradient = model.loss_and_gradient(theta, x, targets)

                def objective(params):
                    probabilities = model.forward(params, x)
                    return -np.log(probabilities[labels, np.arange(samples)]).mean()

                self.assertAlmostEqual(loss, objective(theta))
                self.assertEqual(gradient.shape, theta.shape)
                numeric = np.zeros_like(theta)
                for i in range(theta.size):
                    change = np.zeros_like(theta)
                    change[i] = 1e-5
                    numeric[i] = (objective(theta + change) - objective(theta - change)) / 2e-5
                np.testing.assert_allclose(gradient, numeric, atol=1e-9, rtol=1e-6)

    def test_full_network_taylor_errors(self):
        checks = network_checks()
        self.assertEqual(len(checks), 4)
        for name, (_, zero, first) in checks.items():
            with self.subTest(network=name):
                # Check the small-step regime where higher-order terms are negligible.
                np.testing.assert_allclose(zero[-3:] / zero[-4:-1], 0.5, rtol=0.05)
                np.testing.assert_allclose(first[-3:] / first[-4:-1], 0.25, rtol=0.05)

    def test_rejects_invalid_shapes_and_targets(self):
        with self.assertRaises(ValueError):
            Network(2, (3,), 2, residual_widths=(0,))
        model = Network(2, (3,), 2)
        theta = model.initialize()
        x = np.ones((2, 4))
        with self.assertRaises(ValueError):
            model.forward(theta[:-1], x)
        with self.assertRaises(ValueError):
            model.forward(theta, x.T)
        with self.assertRaises(ValueError):
            model.forward(theta, x[:, :0])
        with self.assertRaises(ValueError):
            model.loss_and_gradient(theta, x, np.ones((2, 1)))
        with self.assertRaises(ValueError):
            model.loss_and_gradient(theta, x, np.zeros((2, 4)))
