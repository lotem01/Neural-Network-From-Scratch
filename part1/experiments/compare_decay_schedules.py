"""Compare halving and inverse-time decay without changing the training setup."""

import csv

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

from part1 import RESULTS_DIR
from part1.experiments.learning_rate_decay import (
    BATCH_SIZE, DATASETS, EPOCHS, INITIAL_RATE, SEEDS, decay, run_schedule,
)
from shared import DATA_DIR
from shared.softmax import add_bias


def inverse_time(epoch):
    """Decrease the initial rate smoothly, with a time scale of 10 epochs."""
    return INITIAL_RATE / (1 + (epoch - 1) / 10)


def main():
    output = RESULTS_DIR / "decay_schedule_comparison"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    schedules = (("Halving", decay), ("Inverse-time", inverse_time))
    colors = {"Halving": "tab:blue", "Inverse-time": "tab:orange"}
    for name, filename in DATASETS.items():
        data = loadmat(DATA_DIR / filename)
        train_x, train_y = add_bias(data["Yt"]), data["Ct"]
        val_x, val_y = add_bias(data["Yv"]), data["Cv"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        print(f"\n{name}", flush=True)
        for label, schedule in schedules:
            histories = []
            for seed in SEEDS:
                weights, history = run_schedule(train_x, train_y, val_x, val_y, seed, schedule)
                histories.append(history)
                late = history[-20:]
                rows.append((name, label, seed, history[-1, 4], history[-1, 2],
                             np.mean(late[:, 4]), np.std(late[:, 4]),
                             np.mean(np.abs(np.diff(late[:, 4]))), np.mean(late[:, 2])))
                np.savez(output / f"{name}_{label.lower().replace('-', '_')}_seed{seed}.npz",
                         history=history, weights=weights)
                print(f"  {label}, seed={seed}: final accuracy={100*history[-1, 4]:.2f}%, "
                      f"final loss={history[-1, 2]:.6f}, "
                      f"last-20 mean change={100*np.mean(np.abs(np.diff(late[:, 4]))):.2f} pp", flush=True)
            histories = np.array(histories)
            for history in histories:
                axes[0].plot(history[:, 0], 100 * history[:, 4], color=colors[label], alpha=0.15)
                axes[1].plot(history[:, 0], history[:, 2], color=colors[label], alpha=0.15)
            axes[0].plot(histories[0, :, 0], 100 * histories[:, :, 4].mean(axis=0),
                         color=colors[label], label=label)
            axes[1].plot(histories[0, :, 0], histories[:, :, 2].mean(axis=0),
                         color=colors[label], label=label)
        axes[0].set_ylabel("Validation accuracy (%)")
        axes[1].set_ylabel("Validation cross-entropy")
        for ax in axes:
            ax.set_xlabel("Epoch")
            ax.grid(True, alpha=0.3)
            ax.legend()
        fig.suptitle(f"{name}: mean of 3 seeds (faint lines show each seed)")
        fig.tight_layout()
        fig.savefig(output / f"{name}_schedules.png", dpi=160)
        plt.close(fig)
    with (output / "trials.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "schedule", "seed", "final_validation_accuracy",
                         "final_validation_loss", "last20_mean_accuracy", "last20_accuracy_std",
                         "last20_mean_absolute_accuracy_change", "last20_mean_loss"])
        writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, schedule in schedules:
        epochs = np.arange(1, EPOCHS + 1)
        ax.plot(epochs, [schedule(int(epoch)) for epoch in epochs], label=label)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning rate")
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_title(f"Learning-rate schedules (initial rate {INITIAL_RATE:g}, batch {BATCH_SIZE})")
    fig.tight_layout()
    fig.savefig(output / "learning_rates.png", dpi=160)
    plt.close(fig)
    print(f"\nSaved results to {output}")


if __name__ == "__main__":
    main()
