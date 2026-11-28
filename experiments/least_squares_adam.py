"""Verify mini-batch Adam on a synthetic least-squares problem."""

from pathlib import Path

import numpy as np

from optimizer import minimize


def least_squares(weights, features, targets):
    """Return mean half-squared error and its gradient."""
    residual = weights.T @ features - targets
    loss = np.sum(residual**2) / (2 * features.shape[1])
    gradient = features @ residual.T / features.shape[1]
    return loss, gradient


def main():
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(42)
    features = rng.standard_normal((5, 200))
    true_weights = rng.standard_normal((5, 1))
    targets = true_weights.T @ features + 0.1 * rng.standard_normal((1, 200))
    initial_weights = np.zeros((5, 1))
    reference_weights = np.linalg.lstsq(features.T, targets.T, rcond=None)[0]
    reference_loss, _ = least_squares(reference_weights, features, targets)

    print(f"Least-squares reference loss: {reference_loss:.8f}")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for learning_rate in (0.01, 0.003):
        distances = []

        def record(epoch, weights, loss):
            distances.append(np.linalg.norm(weights - reference_weights))
            return False

        weights, losses = minimize(least_squares, initial_weights, features, targets,
                                   learning_rate=learning_rate, batch_size=20,
                                   epochs=150, seed=42, on_epoch=record)
        gaps = np.maximum(losses - reference_loss, np.finfo(float).tiny)
        epochs = np.arange(len(losses))
        label = f"Learning rate {learning_rate:g}"
        axes[0].semilogy(epochs, distances, label=label)
        axes[1].semilogy(epochs, gaps, label=label)
        print(f"{label}: final loss={losses[-1]:.8f}, "
              f"loss gap={losses[-1] - reference_loss:.8g}, "
              f"distance to reference={np.linalg.norm(weights - reference_weights):.8f}")

    axes[0].set_ylabel("Distance to reference weights")
    axes[1].set_ylabel("Loss minus reference loss")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    fig.suptitle("Adam convergence on synthetic least squares")
    fig.tight_layout()
    output = Path("results/adam_least_squares.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f"Plot saved to {output}")


if __name__ == "__main__":
    main()
