"""Direct Jacobian transpose tests for the standard tanh layer."""

import numpy as np

from part2 import RESULTS_DIR
from part2.layers import dense_backward, dense_forward


K = np.arange(1, 9)
STEPS = 0.1 * 0.5**K


def directional_errors(forward, arguments, index, upstream, gradient, direction):
    """Perturb one argument and test <upstream, J d> = <J.T upstream, d>."""
    output = forward(*arguments)
    slope = np.sum(gradient * direction)
    changes = []
    for step in STEPS:
        perturbed = list(arguments)
        perturbed[index] = arguments[index] + step * direction
        delta = forward(*perturbed) - output
        changes.append(np.sum(upstream * delta))
    changes = np.asarray(changes)
    return np.abs(changes), np.abs(changes - STEPS * slope)


def dense_checks(seed=42):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(3, 8))
    weights = rng.normal(scale=0.5, size=(4, 3))
    bias = rng.normal(scale=0.2, size=(4, 1))
    arguments = (x, weights, bias)
    output = dense_forward(*arguments)
    upstream = rng.normal(size=output.shape)
    gradients = dense_backward(x, weights, output, upstream)

    errors = {}
    for index, name in enumerate(("Input X", "Weights W", "Bias b")):
        direction = rng.normal(size=arguments[index].shape)
        direction /= np.linalg.norm(direction)
        errors[name] = directional_errors(
            dense_forward, arguments, index, upstream, gradients[index], direction
        )
    return errors


def main():
    import matplotlib.pyplot as plt

    errors = dense_checks()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharey=True)
    for ax, (name, (zero, first)) in zip(axes, errors.items()):
        print(f"\n{name}")
        print("k    Zero-order error    First-order error")
        for k, e0, e1 in zip(K, zero, first):
            print(f"{k}    {e0:16.8e}    {e1:17.8e}")
        ax.semilogy(K, zero, "o-", color="#22619c", label="Zero-order error")
        ax.semilogy(K, first, "s-", color="#bc501a", label="First-order error")
        ax.set(title=name, xlabel="k", xticks=K)
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel("Absolute error")
    fig.suptitle(r"Standard tanh layer – Jacobian transpose tests    $\epsilon_k = 0.1\cdot 2^{-k}$")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    path = RESULTS_DIR / "dense_jacobian_check.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
