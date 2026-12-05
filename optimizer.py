import numpy as np

ADAM_EPSILON = 0.1
BASELINE_EPSILON = 1e-8  # Fixed for comparisons with the original experiments.


def halving_rate(initial_rate, epoch):
    return initial_rate * 0.5 ** ((epoch - 1) // 10)


class SGD:
    def __init__(self, learning_rate=0.01):
        self.learning_rate = learning_rate

    def step(self, weights, gradient):
        return weights - self.learning_rate * gradient


class Adam:

    def __init__(self, weights, learning_rate=0.01, beta1=0.9, beta2=0.999, epsilon=ADAM_EPSILON):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.first_moment = np.zeros_like(weights, dtype=float)
        self.second_moment = np.zeros_like(weights, dtype=float)
        self.steps = 0

    def step(self, weights, gradient):
        self.steps += 1
        self.first_moment = self.beta1 * self.first_moment + (1 - self.beta1) * gradient
        self.second_moment = self.beta2 * self.second_moment + (1 - self.beta2) * gradient**2
        corrected_first = self.first_moment / (1 - self.beta1**self.steps)
        corrected_second = self.second_moment / (1 - self.beta2**self.steps)
        return weights - self.learning_rate * corrected_first / (np.sqrt(corrected_second) + self.epsilon)


def minimize(loss_and_gradient, initial_weights, features, targets, *,
             learning_rate=0.01, batch_size=32, epochs=100, seed=42,
             on_epoch=None, learning_rate_schedule=None, method="adam", epsilon=None):

    sample_count = features.shape[1]
    if sample_count == 0 or targets.shape[1] != sample_count:
        raise ValueError("features and targets must have the same nonzero number of columns")
    if batch_size <= 0 or epochs < 0:
        raise ValueError("batch_size must be positive and epochs must be nonnegative")

    weights = np.array(initial_weights, dtype=float, copy=True)
    if method == "adam":
        if epsilon is None:
            epsilon = ADAM_EPSILON
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("Adam epsilon must be positive and finite")
        optimizer = Adam(weights, learning_rate=learning_rate, epsilon=epsilon)
    elif method == "sgd":
        if epsilon is not None:
            raise ValueError("epsilon applies only to Adam")
        optimizer = SGD(learning_rate=learning_rate)
    else:
        raise ValueError("method must be 'adam' or 'sgd'")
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
