# Project context

## Goal and assignment

Build a neural network classifier from scratch to learn the mathematics, optimization, and engineering behind deep learning frameworks. The supplied brief currently specifies Part I: implement stable softmax regression and its weight/bias gradients, demonstrate the gradient test, implement and verify SGD or a variant on synthetic least squares, and run softmax experiments on GMM plus either SwissRoll or Peaks. Report training and validation accuracy and loss by epoch, experiments with learning rates and batch sizes, and the requested plots and optimizer code. Part I is worth 30%; its stated deadline is December 10, without a year explicitly attached to that date.

## 2026-11-20: project setup and data inspection

### Decisions and reasons

- Use Python 3.13 in a local `.venv`, with NumPy, SciPy, and Matplotlib: these support vectorized numerical work, MATLAB data files, and the required plots. Isolation avoids altering system packages, at the cost of a separate installation.
- Keep the original archive in Downloads and extract its three named `.mat` files to `data/`. Compare extracted bytes with the archive to verify the inputs were preserved. At the user's request, include the three files in Git so collaborators can run the project immediately. This adds approximately 1 MB to the repository and shares the supplied course data with repository collaborators.
- Keep samples in columns: features have shape `features × samples` and targets have shape `classes × samples`. This matches the supplied data and course notes; Python examples that use samples in rows will need their formulas adapted.
- Simplified the inspection script to check the chosen column layout directly: feature and label column counts must match, and each label column must be one-hot. This is easier to explain than trying both orientations; the script does not automatically detect or convert transposed input.
- Start with the original feature values, without normalization. This keeps the baseline simple and close to the supplied data, although different feature scales may make SGD more sensitive to its learning rate. If needed later, evaluate normalization using training-set statistics only and apply the same transformation to validation data.
- Use plain scripts and a small dependency list. This is easier to understand for a course project, though it provides less automation than a larger project framework.
- Pin the installed direct and transitive package versions in `requirements.txt` for repeatability on Python 3.13 and Windows. This may require updating versions for other platforms or future security fixes.
- The user requested connecting the project to their GitHub repository. Ignore the virtual environment and generated files, while tracking the course datasets at the user's request.
- Keep code precise, purposeful, and easy to explain in a frontal review. Prefer simple, readable implementations and document meaningful decisions and trade-offs as the project develops.

### Environment and obstacles

See `README.md` for setup and inspection commands. Creating the virtual environment initially failed because Python could not write to its temporary directory under the sandbox; rerunning with approved elevated access succeeded. Package installation also required approved network access.

### Verification

The three extracted files were compared byte-for-byte with their entries in `HW1_Data.zip`; all matched. The inspection script found all four expected arrays in each file. All arrays are `float32`, with samples in columns and features or classes in rows. All labels are one-hot, and training and validation feature and class dimensions match.

| Dataset | Features | Classes | Training samples | Validation samples |
| --- | ---: | ---: | ---: | ---: |
| SwissRoll | 2 | 2 | 20,000 | 5,000 |
| Peaks | 2 | 5 | 25,000 | 6,250 |
| GMM | 5 | 5 | 25,000 | 6,250 |

Class counts are approximately balanced; exact counts and every array shape are printed by `scripts/inspect_data.py`. Inspection only reads the files.

Two fresh inspection runs both exited successfully and produced identical output. `pip check` reported no broken dependencies. NumPy 2.5.5, SciPy 1.18.1, and Matplotlib 3.11.2 imported successfully. Matplotlib reported a cache-directory permissions warning in the restricted sandbox; future plotting commands may need `MPLCONFIGDIR` set to a writable project directory. No plotting was required for this step.

## 2026-11-20: softmax loss and gradient

- Added `softmax.py` with an `add_bias` helper and `loss_and_gradient`. Features (including the bias row) have shape `(features + 1, samples)`, weights have shape `(features + 1, classes)`, and targets have shape `(classes, samples)`. Biases are the final weight row. This follows the course notation and avoids separate bias derivatives; the trade-off is explicitly adding a row of ones.
- For scores `W.T @ X`, subtract the largest score per sample before computing log probabilities. Compute the loss directly from log probabilities, which avoids both exponential overflow and taking the logarithm of an underflowed probability. The gradient is `X @ (P - C).T / samples`; it applies to targets whose columns sum to one. The functions do not normalize inputs or loop over samples.
- Added a reproducible directional gradient test with seed 42 and a generated plot in `results/softmax_gradient_check.png`. The direction includes the bias weights. Halving the step approximately halves the loss change and quarters the first-order Taylor remainder, as expected. The plot is generated locally and ignored by Git; its script is tracked.
- Three unit checks passed: a hand-computed loss and gradient including bias, finite results with extreme logits, and central-difference checks of every weight. A smoke check on the first 100 training samples of each supplied dataset produced the expected uniform-class loss `log(number of classes)` at zero weights.

- Changed the gradient-test plot to the notes' format (section 2.10.1): ε_k = 0.1·0.5^k for k = 1..8, both errors on a semilogy plot against k. The zero-order error halves and the first-order error quarters at each step. The direction is still normalized and includes the bias row; the inner product with the gradient is trace(dᵀG) (section 2.10.5).

## 2026-11-22: Adam optimizer

- Pulled the user's gradient-test graph changes from `origin/main` before starting; retained the updated plot and its notes format.
- Added `optimizer.py`: `Adam.step` maintains exponential averages of the gradient and squared gradient, applies bias correction, and updates one weight array. `minimize` shuffles column-oriented samples each epoch, uses every mini-batch including a smaller final batch, and evaluates full-data loss before training and after each epoch. It accepts the existing softmax objective interface and creates fresh optimizer state on each call.
- Adam was chosen as requested. Its coordinate-specific adaptive updates can make tuning easier, but it stores two extra arrays and its learning rate still needs tuning. The default learning rate is 0.01; beta1=0.9, beta2=0.999, epsilon=1e-8. Full-data loss each epoch makes progress easy to inspect but adds computation; it is not used in the update. The optimizer operates on one weight array; multi-layer models can later extend this interface if needed.
- Added a seeded synthetic least-squares experiment and compared against `numpy.linalg.lstsq`. With 200 samples, batch size 20, and 150 epochs, loss fell from 0.57937783 to 0.00471653; the direct solution's loss was 0.00469126. The gap is expected because mini-batch gradients remain noisy with a constant learning rate. The plot is generated at `results/adam_least_squares.png` and is not tracked.
- Verification covers hand-calculated bias-corrected Adam steps, convergence and seeded reproducibility, complete mini-batch coverage, compatibility with softmax, existing softmax checks, and the pulled gradient-test script.

## Next steps

Run the required softmax classification experiments on GMM and either SwissRoll or Peaks. Record training and validation loss and accuracy by epoch, compare learning rates and batch sizes, and prepare the report plots.
