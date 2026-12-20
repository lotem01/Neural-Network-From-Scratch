"""Direct Jacobian transpose tests for the dense layer and residual block."""

import numpy as np

from part2 import RESULTS_DIR
from part2.layers import dense_backward, dense_forward, residual_backward, residual_forward


K = np.arange(1, 9)
STEPS = 0.1 * 0.5**K


def directional_errors(forward, arguments, index, output_gradient, gradient, direction):
    """Test <G, J d> = <J.T G, d> with G = output_gradient."""
    output = forward(*arguments)
    slope = np.sum(gradient * direction)
    changes = []
    for step in STEPS:
        perturbed = list(arguments)
        perturbed[index] = arguments[index] + step * direction
        delta = forward(*perturbed) - output
        changes.append(np.sum(output_gradient * delta))
    changes = np.asarray(changes)
    return np.abs(changes), np.abs(changes - STEPS * slope)


def _check_arguments(forward, arguments, names, output_gradient, gradients, rng):
    errors = {}
    for index, (name, argument, gradient) in enumerate(zip(names, arguments, gradients, strict=True)):
        direction = rng.normal(size=argument.shape)
        direction /= np.linalg.norm(direction)
        errors[name] = directional_errors(
            forward, arguments, index, output_gradient, gradient, direction
        )
    return errors


def dense_checks(seed=42):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(3, 8))
    weights = rng.normal(scale=0.5, size=(4, 3))
    bias = rng.normal(scale=0.2, size=(4, 1))
    arguments = (x, weights, bias)
    output = dense_forward(*arguments)
    output_gradient = rng.normal(size=output.shape)
    gradients = dense_backward(x, weights, output, output_gradient)
    names = ("Input X", "Weights W", "Bias b")
    return _check_arguments(dense_forward, arguments, names, output_gradient, gradients, rng)


def residual_checks(seed=42):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(3, 8))
    w1 = rng.normal(scale=0.5, size=(4, 3))
    b1 = rng.normal(scale=0.2, size=(4, 1))
    w2 = rng.normal(scale=0.5, size=(3, 4))
    b2 = rng.normal(scale=0.2, size=(3, 1))
    arguments = (x, w1, b1, w2, b2)
    output_gradient = rng.normal(size=x.shape)
    gradients = residual_backward(*arguments, output_gradient)
    names = ("Input X", "Weights W1", "Bias b1", "Weights W2", "Bias b2")
    return _check_arguments(residual_forward, arguments, names, output_gradient, gradients, rng)


def plot_checks(errors, title, path):
    import matplotlib.pyplot as plt

    rows = 2 if len(errors) == 5 else 1
    fig, axes = plt.subplots(rows, 3, figsize=(12, 4.5 * rows), sharey="row")
    axes = axes.ravel()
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
    if rows == 2:
        axes[3].set_ylabel("Absolute error")
        axes[5].axis("off")
        axes[5].text(0.05, 0.75, "Why the lower curves flatten", fontsize=12, weight="bold")
        axes[5].text(0.05, 0.65, "The output is affine in W2 and b2.\n"
                     "The first-order prediction is exact\n"
                     "in real arithmetic. The remaining\n"
                     "error comes from rounding.", va="top", linespacing=1.5)
    fig.suptitle(title + r" – Jacobian transpose tests    $\epsilon_k = 0.1\cdot 2^{-k}$")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"\nSaved {path}")


def main():
    plot_checks(dense_checks(), "Standard tanh layer", RESULTS_DIR / "dense_jacobian_check.png")
    plot_checks(residual_checks(), "Residual block", RESULTS_DIR / "residual_jacobian_check.png")


if __name__ == "__main__":
    main()
