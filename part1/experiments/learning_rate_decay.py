"""Check loss sensitivity and compare constant versus decaying Adam rates."""

import csv

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

from part1 import RESULTS_DIR
from part1.experiments.batch_size_diagnostics import reference_solution
from part1.experiments.softmax_classification import accuracy
from shared import DATA_DIR
from shared.optimizer import BASELINE_EPSILON, halving_rate, minimize
from shared.softmax import add_bias, loss_and_gradient


DATASETS = {"SwissRoll": "SwissRollData.mat", "GMM": "GMMData.mat"}
INITIAL_RATE = 0.01
BATCH_SIZE = 128
EPOCHS = 80
SEEDS = (42, 43, 44)


def decay(epoch):
    """Use 0.01 for epochs 1–10, then halve every 10 epochs."""
    return halving_rate(INITIAL_RATE, epoch)


def run_schedule(train_x, train_y, val_x, val_y, seed, schedule):
    history = []

    def record(epoch, weights, train_loss):
        val_loss, _ = loss_and_gradient(weights, val_x, val_y)
        history.append((epoch, train_loss, val_loss,
                        accuracy(weights, train_x, train_y),
                        accuracy(weights, val_x, val_y)))
        return False

    initial = np.zeros((train_x.shape[0], train_y.shape[0]))
    weights, _ = minimize(loss_and_gradient, initial, train_x, train_y,
                          learning_rate=INITIAL_RATE, batch_size=BATCH_SIZE, epsilon=BASELINE_EPSILON,
                          epochs=EPOCHS, seed=seed, on_epoch=record,
                          learning_rate_schedule=schedule)
    return weights, np.asarray(history)


def main():
    output = RESULTS_DIR / "learning_rate_decay"
    output.mkdir(parents=True, exist_ok=True)
    trial_rows = []
    sensitivity_rows = []
    for name, filename in DATASETS.items():
        data = loadmat(DATA_DIR / filename)
        train_x, train_y = add_bias(data["Yt"]), data["Ct"]
        val_x, val_y = add_bias(data["Yv"]), data["Cv"]
        reference, result = reference_solution(train_x, train_y)
        if not result.success:
            raise RuntimeError(f"Full-data reference did not converge for {name}: {result.message}")
        train_loss, _ = loss_and_gradient(reference, train_x, train_y)
        validation_loss, _ = loss_and_gradient(reference, val_x, val_y)
        validation_accuracy = accuracy(reference, val_x, val_y)
        # Softmax does not change if the same vector is added to every class weight.
        centered = reference - reference.mean(axis=1, keepdims=True)
        rng = np.random.default_rng(7)
        nudged_accuracies, nudged_losses = [], []
        for _ in range(200):
            direction = rng.standard_normal(reference.shape)
            direction /= np.linalg.norm(direction)
            perturbed = reference + 0.02 * direction
            nudged_accuracies.append(accuracy(perturbed, val_x, val_y))
            nudged_losses.append(loss_and_gradient(perturbed, val_x, val_y)[0])
        sensitivity_rows.append((name, train_loss, validation_loss, validation_accuracy,
                                 np.linalg.norm(centered), min(nudged_accuracies),
                                 max(nudged_accuracies), min(nudged_losses), max(nudged_losses)))
        print(f"\n{name}: train loss={train_loss:.6f}, uniform loss={np.log(train_y.shape[0]):.6f}, "
              f"centered weight norm={np.linalg.norm(centered):.6f}, "
              f"validation accuracy={100*validation_accuracy:.2f}%", flush=True)
        print(f"  200 perturbations of norm 0.02: accuracy="
              f"{100*min(nudged_accuracies):.2f}–{100*max(nudged_accuracies):.2f}%, "
              f"validation loss={min(nudged_losses):.6f}–{max(nudged_losses):.6f}", flush=True)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for label, schedule in (("constant", None), ("halved every 10 epochs", decay)):
            for seed in SEEDS:
                weights, history = run_schedule(train_x, train_y, val_x, val_y, seed, schedule)
                late = history[-20:]
                mean_change = np.mean(np.abs(np.diff(late[:, 4])))
                trial_rows.append((name, label, seed, history[-1, 4], history[-1, 2],
                                   np.mean(late[:, 4]), np.std(late[:, 4]), mean_change,
                                   np.mean(late[:, 2])))
                np.savez(output / f"{name}_{label.replace(' ', '_')}_seed{seed}.npz",
                         history=history, weights=weights)
                print(f"  {label}, seed={seed}: final accuracy={100*history[-1, 4]:.2f}%, "
                      f"last-20 mean={100*np.mean(late[:, 4]):.2f}%, "
                      f"successive change={100*mean_change:.2f} pp", flush=True)
                if seed == SEEDS[0]:
                    axes[0].plot(history[:, 0], 100 * history[:, 4], label=label)
                    axes[1].plot(history[:, 0], history[:, 2], label=label)
        axes[0].set_ylabel("Validation accuracy (%)")
        axes[1].set_ylabel("Validation cross-entropy")
        for ax in axes:
            ax.set_xlabel("Epoch")
            ax.grid(True, alpha=0.3)
            ax.legend()
        fig.suptitle(f"{name}: Adam learning-rate schedule (seed {SEEDS[0]})")
        fig.tight_layout()
        fig.savefig(output / f"{name}_decay_comparison.png", dpi=160)
        plt.close(fig)

    with (output / "trials.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "schedule", "seed", "final_validation_accuracy",
                         "final_validation_loss", "last20_mean_accuracy", "last20_accuracy_std",
                         "last20_mean_absolute_accuracy_change", "last20_mean_loss"])
        writer.writerows(trial_rows)
    with (output / "sensitivity.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "reference_train_loss", "reference_validation_loss",
                         "reference_validation_accuracy", "centered_weight_norm",
                         "min_nudged_accuracy", "max_nudged_accuracy",
                         "min_nudged_validation_loss", "max_nudged_validation_loss"])
        writer.writerows(sensitivity_rows)
    print(f"\nSaved results to {output}")


if __name__ == "__main__":
    main()
