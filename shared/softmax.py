"""Softmax regression for data arranged as columns."""

import numpy as np


def add_bias(features):
    return np.vstack((features, np.ones((1, features.shape[1]))))


def log_probabilities(weights, features):
    """Stable log probabilities, one column per sample."""
    scores = weights.T @ features
    shifted_scores = scores - np.max(scores, axis=0, keepdims=True)
    return shifted_scores - np.log(
        np.sum(np.exp(shifted_scores), axis=0, keepdims=True)
    )


def loss_and_gradient(weights, features, targets, *, return_input_gradient=False):
    """Return mean cross-entropy and dW, optionally followed by d(features).

    The input gradient matches the supplied features, including a bias row
    if the caller added one. Target columns are probability distributions.
    """
    log_probs = log_probabilities(weights, features)
    sample_count = features.shape[1]
    loss = -np.sum(targets * log_probs) / sample_count
    error = np.exp(log_probs) - targets
    gradient = features @ error.T / sample_count
    if return_input_gradient:
        return loss, gradient, weights @ error / sample_count
    return loss, gradient
