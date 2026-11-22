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

    weights, losses = minimize(least_squares, initial_weights, features, targets,
                               learning_rate=0.01, batch_size=20, epochs=150, seed=42)
    print(f"Initial loss: {losses[0]:.8f}")
    print(f"Final loss:   {losses[-1]:.8f}")
    print(f"Least-squares reference loss: {reference_loss:.8f}")
    print(f"Distance to reference weights: {np.linalg.norm(weights - reference_weights):.8f}")

    plt.semilogy(np.arange(len(losses)), losses, label="Adam loss")
    plt.axhline(reference_loss, color="black", linestyle="--", label="Least-squares reference")
    plt.xlabel("Epoch")
    plt.ylabel("Mean half-squared error")
    plt.title("Adam on synthetic least squares")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    output = Path("results/adam_least_squares.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=160)
    plt.close()
    print(f"Plot saved to {output}")


if __name__ == "__main__":
    main()
