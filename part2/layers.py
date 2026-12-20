"""Neural network layers with one sample per column."""

import numpy as np


def _check_dimensions(x, weights):
    if x.ndim != 2 or weights.ndim != 2 or weights.shape[1] != x.shape[0]:
        raise ValueError("expected x (inputs, samples) and weights (outputs, inputs)")


def dense_forward(x, weights, bias):
    """Map (inputs, samples) to (outputs, samples) with a shared bias column."""
    _check_dimensions(x, weights)
    if bias.shape != (weights.shape[0], 1):
        raise ValueError("bias must have shape (outputs, 1)")
    return np.tanh(weights @ x + bias)


def dense_backward(x, weights, output, output_gradient):
    """Given output_gradient = dL/dY, return dx, dW and db.

    Use x, weights and output from the same forward pass. Any averaging over
    samples belongs to the loss and is already included in output_gradient.
    """
    _check_dimensions(x, weights)
    if output.shape != (weights.shape[0], x.shape[1]) or output_gradient.shape != output.shape:
        raise ValueError("output and output_gradient must both have shape (outputs, samples)")

    # The derivative of tanh(z) is 1 - tanh(z)^2.
    dz = output_gradient * (1 - output**2)
    dx = weights.T @ dz
    dw = dz @ x.T
    db = dz.sum(axis=1, keepdims=True)
    return dx, dw, db


def _residual_hidden(x, w1, b1, w2, b2):
    """Compute the hidden activation and check the skip connection dimensions."""
    hidden = dense_forward(x, w1, b1)
    if w2.shape != (x.shape[0], hidden.shape[0]):
        raise ValueError("w2 must have shape (features, hidden units)")
    if b2.shape != (x.shape[0], 1):
        raise ValueError("b2 must have shape (features, 1)")
    return hidden


def residual_forward(x, w1, b1, w2, b2):
    """Add a learned correction to x, preserving its (features, samples) shape."""
    hidden = _residual_hidden(x, w1, b1, w2, b2)
    correction = w2 @ hidden + b2
    return x + correction


def residual_backward(x, w1, b1, w2, b2, output_gradient):
    """Given output_gradient = dL/dY, return dx, dW1, db1, dW2 and db2."""
    hidden = _residual_hidden(x, w1, b1, w2, b2)
    if output_gradient.shape != x.shape:
        raise ValueError("output_gradient must have the same shape as x")

    dw2 = output_gradient @ hidden.T
    db2 = output_gradient.sum(axis=1, keepdims=True)
    dh = w2.T @ output_gradient
    dx_branch, dw1, db1 = dense_backward(x, w1, hidden, dh)

    # The identity path passes the incoming gradient through unchanged.
    dx = output_gradient + dx_branch
    return dx, dw1, db1, dw2, db2
