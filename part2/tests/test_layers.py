import unittest

import numpy as np

from part2.experiments.jacobian_check import dense_checks
from part2.layers import dense_backward, dense_forward


class DenseLayerTests(unittest.TestCase):
    def test_forward_shares_bias_across_samples(self):
        x = np.array([[1., 2., -1.], [3., -1., 2.]])
        weights = np.array([[2., -1.], [1., 1.]])
        bias = np.array([[1.], [-2.]])
        expected = np.tanh([[0., 6., -3.], [2., -1., -1.]])
        np.testing.assert_allclose(dense_forward(x, weights, bias), expected)

    def test_backward_sums_shared_parameter_contributions(self):
        # Both pre-activations are zero, so the tanh derivative is exactly one.
        x = np.array([[1., 2.], [1., 2.]])
        weights = np.array([[1., -1.]])
        output = dense_forward(x, weights, np.zeros((1, 1)))
        dx, dw, db = dense_backward(x, weights, output, np.array([[3., -1.]]))
        np.testing.assert_array_equal(dx, [[3., -1.], [-3., 1.]])
        np.testing.assert_array_equal(dw, [[1., 1.]])
        np.testing.assert_array_equal(db, [[2.]])

    def test_each_derivative_against_central_differences(self):
        rng = np.random.default_rng(7)
        step = 1e-5
        for samples in (1, 5):
            x = rng.normal(size=(3, samples))
            weights = rng.normal(size=(2, 3))
            bias = rng.normal(size=(2, 1))
            upstream = rng.normal(size=(2, samples))
            output = dense_forward(x, weights, bias)
            gradients = dense_backward(x, weights, output, upstream)
            args = (x, weights, bias)
            for i, name in enumerate(("x", "weights", "bias")):
                with self.subTest(samples=samples, variable=name):
                    numeric = np.empty_like(args[i])
                    for index in np.ndindex(args[i].shape):
                        plus, minus = list(args), list(args)
                        change = np.zeros_like(args[i])
                        change[index] = step
                        plus[i] = args[i] + change
                        minus[i] = args[i] - change
                        delta = dense_forward(*plus) - dense_forward(*minus)
                        numeric[index] = np.sum(upstream * delta) / (2 * step)
                    self.assertEqual(gradients[i].shape, args[i].shape)
                    np.testing.assert_allclose(gradients[i], numeric, rtol=1e-6, atol=1e-9)

    def test_rejects_incompatible_dimensions_and_unintended_broadcasts(self):
        x = np.ones((3, 2))
        weights = np.ones((2, 3))
        bias = np.zeros((2, 1))
        with self.assertRaises(ValueError):
            dense_forward(x.T, weights, bias)
        with self.assertRaises(ValueError):
            dense_forward(x, weights, bias.ravel())
        output = dense_forward(x, weights, bias)
        with self.assertRaises(ValueError):
            dense_backward(x, weights, output, np.ones((2, 1)))

    def test_jacobian_transpose_error_orders(self):
        errors = dense_checks()
        self.assertEqual(set(errors), {"Input X", "Weights W", "Bias b"})
        for name, (zero, first) in errors.items():
            with self.subTest(variable=name):
                # Halving the step halves the change and quarters the remainder.
                np.testing.assert_allclose(zero[1:] / zero[:-1], 0.5, rtol=0.05)
                np.testing.assert_allclose(first[1:] / first[:-1], 0.25, rtol=0.05)
