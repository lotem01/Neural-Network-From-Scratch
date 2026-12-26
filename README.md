# Deep Learning from Scratch

A NumPy implementation of classification models, from softmax regression to neural network layers. Each column of the input matrix represents one sample.

| Directory | Contents |
| --- | --- |
| [part2](part2/) | [Network](part2/network.py), [layers](part2/layers.py), [experiments](part2/experiments/), [tests](part2/tests/), [plots](part2/results/) and the [development log](part2/development_log.md) |
| [part1](part1/README.md) | Experiment index, softmax and optimizer tests, figures, trial results, checkpoints and study guides |
| [shared](shared/) | [Softmax loss](shared/softmax.py), [Adam and SGD](shared/optimizer.py) and [dataset inspection](shared/inspect_data.py) |
| [data](data/) | SwissRoll, Peaks and GMM training and validation data |

## Setup (Windows PowerShell)

From the project directory, with Python 3.13 installed, create the environment and install the dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The three original `.mat` files are included in `data/`. They were extracted without modification from the supplied `HW1_Data.zip` archive.

Dependencies are pinned to the versions verified on Windows with Python 3.13. Other platforms or Python versions may need different compatible versions.

## Run checks

Run these commands from the repository root. The first command checks the dataset shapes, one-hot labels and class counts. The second runs the tests for both parts.

```powershell
.\.venv\Scripts\python.exe -m shared.inspect_data
.\.venv\Scripts\python.exe -m unittest discover -v
```

## Part 2 | Complete network

Task 3 connects the tanh layers to the shared softmax classifier. The [network](part2/network.py) accepts an input dimension, a sequence of dense widths and a class count. Each optional residual width adds one block with that internal width. The block preserves the width of its input. For the assignment's layer count L, count each dense layer and each residual block once, then add one for softmax.

```python
from part2.network import Network

standard = Network(2, (4, 4), 2)                    # Two dense layers
residual = Network(2, (4,), 2, residual_widths=(4,))  # Projection and one block
theta = residual.initialize(seed=42)
print(residual.parameter_count)  # 62, including the classifier and biases
```

Use features shaped `(input_dim, samples)` and one-hot labels shaped `(num_classes, samples)`. The network adds the classifier bias row internally. Pass `model.loss_and_gradient` and the flat initial vector to the shared optimizer. For an executable example see the [XOR training test](part2/tests/test_network_training.py).

Run these commands from the repository root to verify the network and regenerate the [gradient plots](part2/results/network_gradient_check.png) and [numerical results](part2/results/network_gradient_check.csv).

```powershell
.\.venv\Scripts\python.exe -m unittest part2.tests.test_network part2.tests.test_network_training -v
.\.venv\Scripts\python.exe -m part2.experiments.network_gradient_check
```

The experiment perturbs every weight and bias together, including softmax, and measures the change in mean cross-entropy. The tests also compare individual derivatives with central differences and train both architectures on the four XOR points with Adam and SGD.

## Part 2 | Standard layer and residual block

Task 1 implements a fully connected tanh layer. Task 2 reuses it inside a residual block with an identity skip connection. The [development log](part2/development_log.md) explains both backward passes. Run the Part 2 tests and regenerate both Jacobian transpose figures from the repository root.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s part2/tests -v
.\.venv\Scripts\python.exe -m part2.experiments.jacobian_check
```

The [standard layer plots](part2/results/dense_jacobian_check.png) check the input, weights and bias. The [residual block plots](part2/results/residual_jacobian_check.png) check the input, both weight matrices and both biases. Halving the step should roughly halve the zero-order error and quarter the first-order error for nonlinear dependencies. The residual block is affine in W2 and b2, so their first-order errors are already at rounding precision.

## Part 1 | Softmax regression

Use the [Part 1 experiment index](part1/README.md) to find the commands for each experiment and its original results. Regenerating a plot or training run can update tracked files.
