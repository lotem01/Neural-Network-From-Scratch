# Deep Learning from Scratch

Part I starts with softmax regression and a reusable stochastic optimizer. The current stage sets up Python and inspects the supplied data. See [context.md](context.md) for decisions, findings, and next steps.

## Setup (Windows PowerShell)

From the project directory, with Python 3.13 installed:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The three original `.mat` files are included in `data/`. They were extracted without modification from the supplied `HW1_Data.zip` archive.

Dependencies are pinned to the versions verified on Windows with Python 3.13. Other platforms or Python versions may need different compatible versions.

## Inspect the data

```powershell
.\.venv\Scripts\python.exe scripts\inspect_data.py
```

The script reports matrix shapes and data types, checks the supplied train/validation splits and one-hot labels, and prints class counts. A warning or error makes the script exit with a nonzero status so unexpected formats do not pass unnoticed. It does not transform the data.

## Softmax regression

`softmax.py` implements the mean cross-entropy loss and its analytical gradient. Samples are columns. `add_bias` appends a row of ones to the features; the last row of the weight matrix then holds the class biases. Targets are one-hot columns (or probability columns that sum to one). The implementation subtracts the largest score for each sample before computing log probabilities, avoiding exponential overflow.

Run the checks and create the assignment's gradient-test plot from the project directory:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m experiments.gradient_check
```

The second command saves `results/softmax_gradient_check.png` and prints, for each k with ε = 0.1·0.5^k, the zero-order error |F(W + εd) − F(W)| and the first-order error |F(W + εd) − F(W) − ε⟨d, ∇F⟩|. As in the course notes (section 2.10.1), both are plotted on a semilogarithmic scale against k. The current results are tracked in Git; rerunning an experiment may update them.

## Adam optimizer

`optimizer.py` implements Adam and a mini-batch training loop. The loop accepts any function with the same `(weights, features, targets) -> (loss, gradient)` interface as the softmax function. Each epoch shuffles the sample columns, updates on each mini-batch, and records the full training loss. The returned history starts with the loss before training. A seed makes the shuffle reproducible.

Run the synthetic least-squares demonstration:

```powershell
.\.venv\Scripts\python.exe -m experiments.least_squares_adam
```

It compares Adam with NumPy's direct least-squares solution and plots distance to the reference weights and loss gap for learning rates 0.01 and 0.003. The plot is saved to `results/adam_least_squares.png`. Adam's defaults here are learning rate `0.01`, β₁ `0.9`, β₂ `0.999`, and ε `1e-8`. The learning rate, batch size, number of epochs, and seed can be set when calling `minimize`.

## Softmax classification experiments

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m experiments.softmax_classification
```

The script runs SwissRoll and GMM with initial learning rates 0.001, 0.01, 0.05 and batch sizes 128, 512, using seed 42. The learning rate is halved every 10 epochs: epochs 1–10 use the initial rate, 11–20 use half, and so on. It starts with zero weights and does not normalize the data. It evaluates both full data splits at epoch 0 and after every epoch, stopping after at least 30 epochs when the best checkpoint has not improved for 20 epochs, or after 120 epochs. It selects the best validation accuracy (validation loss breaks ties), saves a plot and checkpoint for each selected run, and records every trial in `results/softmax_classification_halving/`. The plots show all epochs actually run and mark the selected checkpoint. Earlier constant-rate results remain in `results/softmax_classification/`.

The validation split is used for checkpoint and hyperparameter selection; its score is therefore not an independent test estimate. The assignment supplies no separate test split.

To compare larger learning rates against the previous 0.05 baseline, run:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m experiments.compare_learning_rates
```

The script compares initial rates 0.05, 0.1, 0.3 and 0.5 at batch sizes 128 and 512, using the selected halving schedule. It saves the first-30-epoch comparison plots, full per-run plots and histories, and summary statistics under `results/learning_rate_comparison_halving/`. The earlier constant-rate results remain in `results/learning_rate_comparison/`.

To repeat the smaller-rate comparison without replacing those results:

```powershell
.\.venv\Scripts\python.exe -m experiments.compare_learning_rates --rates 0.0001 0.001 0.01 --output results/small_learning_rates_halving
```

To compare batch sizes 32, 128 and 1024 on SwissRoll and GMM and inspect their geometry:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m experiments.batch_size_diagnostics
```

The script records 30 epochs at learning rates 0.001 and 0.01, measures batch-gradient variation at the same full-data solution, and compares the linear classifier with a separate three-nearest-neighbor sanity check. The latter is a diagnostic, not the assigned model. Plots, histories, and summary tables are saved to `results/batch_size_diagnostics/`.

To compare a constant learning rate against halving it every 10 epochs, and check sensitivity to small changes in the weights:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m experiments.learning_rate_decay
```

The experiment uses batch size 128, 80 epochs, and seeds 42–44 on SwissRoll and GMM. It saves graphs, histories, and tables to `results/learning_rate_decay/`. The optional `learning_rate_schedule(epoch)` argument to `minimize` sets the rate at the beginning of each epoch without resetting Adam's state; omitting it keeps the original constant-rate behavior.

To compare halving every 10 epochs with inverse-time decay, using the same data and seeds:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m experiments.compare_decay_schedules
```

The plots show all three seeds faintly and their average as a solid line. Results are saved to `results/decay_schedule_comparison/`. This is a historical comparison; the classification experiment uses the selected halving schedule.
