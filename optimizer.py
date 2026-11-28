"""Mini-batch optimization using Adam."""

import numpy as np


def halving_rate(initial_rate, epoch):
    """Keep the initial rate for 10 epochs, then halve it every 10 epochs."""
    return initial_rate * 0.5 ** ((epoch - 1) // 10)


class Adam:
    """Maintain Adam's moving averages for one array of parameters."""

    def __init__(self, weights, learning_rate=0.01, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.first_moment = np.zeros_like(weights, dtype=float)
        self.second_moment = np.zeros_like(weights, dtype=float)
        self.steps = 0

    def step(self, weights, gradient):
        """Return updated weights for one mini-batch gradient."""
        self.steps += 1
        self.first_moment = self.beta1 * self.first_moment + (1 - self.beta1) * gradient
        self.second_moment = self.beta2 * self.second_moment + (1 - self.beta2) * gradient**2
        corrected_first = self.first_moment / (1 - self.beta1**self.steps)
        corrected_second = self.second_moment / (1 - self.beta2**self.steps)
        return weights - self.learning_rate * corrected_first / (np.sqrt(corrected_second) + self.epsilon)


def minimize(loss_and_gradient, initial_weights, features, targets, *,
             learning_rate=0.01, batch_size=32, epochs=100, seed=42,
             on_epoch=None, learning_rate_schedule=None):
    """Train on column-oriented data and return weights and full-data losses.

    The objective receives (weights, features, targets) and returns (loss, gradient).
    The loss history contains the initial loss followed by one loss per epoch.
    Each call starts a new Adam state and does not modify the initial weights.
    If provided, on_epoch(epoch, weights, loss) can return True to stop training.
    learning_rate_schedule(epoch) may set the rate at the start of each epoch.
    """
    sample_count = features.shape[1]
    if sample_count == 0 or targets.shape[1] != sample_count:
        raise ValueError("features and targets must have the same nonzero number of columns")
    if batch_size <= 0 or epochs < 0:
        raise ValueError("batch_size must be positive and epochs must be nonnegative")

    weights = np.array(initial_weights, dtype=float, copy=True)
    optimizer = Adam(weights, learning_rate=learning_rate)
    rng = np.random.default_rng(seed)
    initial_loss, _ = loss_and_gradient(weights, features, targets)
    losses = [initial_loss]
    if on_epoch is not None and on_epoch(0, weights, initial_loss):
        return weights, np.array(losses)

    for epoch in range(1, epochs + 1):
        if learning_rate_schedule is not None:
            optimizer.learning_rate = learning_rate_schedule(epoch)
        indices = rng.permutation(sample_count)
        for start in range(0, sample_count, batch_size):
            batch = indices[start:start + batch_size]
            _, gradient = loss_and_gradient(weights, features[:, batch], targets[:, batch])
            weights = optimizer.step(weights, gradient)
        loss, _ = loss_and_gradient(weights, features, targets)
        losses.append(loss)
        if on_epoch is not None and on_epoch(epoch, weights, loss):
            break

    return weights, np.array(losses)
