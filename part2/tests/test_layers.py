import unittest

import numpy as np

from part2.experiments.jacobian_check import dense_checks, residual_checks
from part2.layers import dense_backward, dense_forward, residual_backward, residual_forward


def central_difference(forward, args, i, output_gradient, step=1e-5):
    """Differentiate the projected output numerically, one entry at a time."""
    numeric = np.empty_like(args[i])
    for index in np.ndindex(args[i].shape):
        plus, minus = list(args), list(args)
        change = np.zeros_like(args[i])
        change[index] = step
        plus[i] = args[i] + change
        minus[i] = args[i] - change
        delta = forward(*plus) - forward(*minus)
        numeric[index] = np.sum(output_gradient * delta) / (2 * step)
    return numeric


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
        for samples in (1, 5):
            x = rng.normal(size=(3, samples))
            weights = rng.normal(size=(2, 3))
            bias = rng.normal(size=(2, 1))
            output_gradient = rng.normal(size=(2, samples))
            output = dense_forward(x, weights, bias)
            gradients = dense_backward(x, weights, output, output_gradient)
            args = (x, weights, bias)
            for i, name in enumerate(("x", "weights", "bias")):
                with self.subTest(samples=samples, variable=name):
                    numeric = central_difference(dense_forward, args, i, output_gradient)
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


class ResidualForwardTests(unittest.TestCase):
    def test_adds_correction_to_each_sample(self):
        x = np.array([[1., 2., -1.], [0., 2., 0.]])
        w1 = np.array([[1., -1.]])
        b1 = np.array([[1.]])
        w2 = np.array([[2.], [-1.]])
        b2 = np.array([[0.5], [-1.]])

        # The single hidden neuron sees 2, 1 and 0 before tanh.
        a, b = np.tanh([2., 1.])
        expected = [[1.5 + 2*a, 2.5 + 2*b, -0.5], [-1. - a, 1. - b, -1.]]
        np.testing.assert_allclose(residual_forward(x, w1, b1, w2, b2), expected)

    def test_zero_correction_preserves_input_exactly(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(3, 8))
        w1 = rng.normal(size=(4, 3))
        b1 = rng.normal(size=(4, 1))
        output = residual_forward(x, w1, b1, np.zeros((3, 4)), np.zeros((3, 1)))
        np.testing.assert_array_equal(output, x)

    def test_rejects_broadcasting_across_features_or_samples(self):
        x = np.ones((3, 3))
        w1 = np.ones((4, 3))
        b1 = np.zeros((4, 1))
        with self.assertRaises(ValueError):
            residual_forward(x, w1, b1, np.ones((1, 4)), np.zeros((3, 1)))
        with self.assertRaises(ValueError):
            residual_forward(x, w1, b1, np.ones((3, 4)), np.zeros(3))


class ResidualBackwardTests(unittest.TestCase):
    def test_combines_both_paths_and_sums_bias_gradients(self):
        x = np.array([[1., 2.], [1., 2.]])
        w1 = np.array([[1., -1.]])
        w2 = np.array([[2.], [-1.]])
        output_gradient = np.array([[3., -1.], [1., 2.]])
        # Hidden values are zero. The derivative of tanh is one at zero.
        dx, dw1, db1, dw2, db2 = residual_backward(
            x, w1, np.zeros((1, 1)), w2, np.zeros((2, 1)), output_gradient
        )
        np.testing.assert_array_equal(dx, [[8., -5.], [-4., 6.]])
        np.testing.assert_array_equal(dw1, [[-3., -3.]])
        np.testing.assert_array_equal(db1, [[1.]])
        np.testing.assert_array_equal(dw2, [[0.], [0.]])
        np.testing.assert_array_equal(db2, [[2.], [3.]])

    def test_zero_second_weights_pass_output_gradient_through_unchanged(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(3, 8))
        output_gradient = rng.normal(size=x.shape)
        dx, dw1, db1, _, _ = residual_backward(
            x, rng.normal(size=(4, 3)), rng.normal(size=(4, 1)),
            np.zeros((3, 4)), np.zeros((3, 1)), output_gradient
        )
        np.testing.assert_array_equal(dx, output_gradient)
        np.testing.assert_array_equal(dw1, np.zeros((4, 3)))
        np.testing.assert_array_equal(db1, np.zeros((4, 1)))

    def test_rejects_broadcastable_output_gradient(self):
        with self.assertRaisesRegex(ValueError, "output_gradient"):
            residual_backward(np.ones((3, 5)), np.ones((4, 3)), np.zeros((4, 1)),
                              np.ones((3, 4)), np.zeros((3, 1)), np.ones((3, 1)))

    def test_each_derivative_against_central_differences(self):
        rng = np.random.default_rng(7)
        for samples, width in ((1, 2), (5, 4)):
            args = (rng.normal(size=(3, samples)), rng.normal(size=(width, 3)),
                    rng.normal(size=(width, 1)), rng.normal(size=(3, width)),
                    rng.normal(size=(3, 1)))
            output_gradient = rng.normal(size=args[0].shape)
            gradients = residual_backward(*args, output_gradient)
            for i, name in enumerate(("x", "w1", "b1", "w2", "b2")):
                with self.subTest(samples=samples, variable=name):
                    numeric = central_difference(residual_forward, args, i, output_gradient)
                    self.assertEqual(gradients[i].shape, args[i].shape)
                    np.testing.assert_allclose(gradients[i], numeric, rtol=1e-6, atol=1e-9)

    def test_jacobian_transpose_error_orders(self):
        errors = residual_checks()
        self.assertEqual(set(errors), {"Input X", "Weights W1", "Bias b1", "Weights W2", "Bias b2"})
        for name, (zero, first) in errors.items():
            with self.subTest(variable=name):
                np.testing.assert_allclose(zero[1:] / zero[:-1], 0.5, rtol=0.05)
                if name in ("Weights W2", "Bias b2"):
                    # With hidden activations fixed, the linear prediction is exact.
                    np.testing.assert_allclose(first, 0, atol=1e-13)
                else:
                    np.testing.assert_allclose(first[1:] / first[:-1], 0.25, rtol=0.05)
