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


def dense_backward(x, weights, output, upstream):
    """Apply the transposed Jacobians to upstream, returning dx, dW and db.

    Use x, weights and output from the same forward pass. Any averaging over
    samples belongs to the loss and is already included in upstream.
    """
    _check_dimensions(x, weights)
    if output.shape != (weights.shape[0], x.shape[1]) or upstream.shape != output.shape:
        raise ValueError("output and upstream must both have shape (outputs, samples)")

    # The derivative of tanh(z) is 1 - tanh(z)^2.
    dz = upstream * (1 - output**2)
    dx = weights.T @ dz
    dw = dz @ x.T
    db = dz.sum(axis=1, keepdims=True)
    return dx, dw, db
