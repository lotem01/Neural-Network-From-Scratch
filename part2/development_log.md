# Part II development log

This log follows our work one task at a time. Each entry records the questions we discussed, the decisions we made, how we verified the work and what remains open. Earlier experiments are in [the Part I notes](../part1/context.md).

## 2026-12-15 — Project setup

### Questions and decisions

- **Is Part II a new project?** We are continuing in the same repository. The network will learn features before the Part I softmax classifier. SwissRoll and GMM give us the same training and validation splits for comparison.
- **What can we reuse?** We can keep the optimizer, data conventions and experiment methodology. In Task 3 we will extend softmax to propagate derivatives to its inputs. Packing parameters into a vector will let us reuse the optimizer's single-array interface, with the added work of mapping slices back to layer shapes.
- **Why use another branch?** A separate branch could isolate development. We chose to stay on `main` and mark the baseline with a local `part-1` tag. The tag preserves the tracked commit. It excludes the two untracked Part I study guides in `output/`.
- **Was the repository current?** The fast-forward-only pull reported that `main` was up to date with `origin/main` at `7d86eac`. All 15 existing tests passed. We verified the local tag points to that commit. The sandbox initially blocked Git metadata writes, so the pull and tag creation were retried with permission.
- **How will we work?** Focus on code, tests and experiments. Keep the report and presentation for a later phase. Explain each task, implement it, verify it, update this log and pause for review before moving on.

## 2026-12-15 — Task 1, standard fully connected layer

### Forward pass

In [layers.py](layers.py), `dense_forward(x, weights, bias)` computes

$$
Z = WX+b, \qquad Y = \tanh(Z).
$$

Each column contains one sample. With $m$ samples, $p$ input features and $q$ output features, the arrays have these shapes.

| Array | Shape | Role |
| --- | --- | --- |
| $X$ | $p \times m$ | Input batch |
| $W$ | $q \times p$ | One row per output feature |
| $b$ | $q \times 1$ | Bias shared across all samples |
| $Y$ | $q \times m$ | Layer output |

The bias stays separate so we can test its derivative independently. A flat bias of length $q$ could accidentally add one value per sample when $m=q$. We require a column and test that the ambiguous shape is rejected.

### Backward pass

Given an upstream derivative $G=\partial L/\partial Y$, the chain rule first gives $D=G\odot(1-Y^2)$, where the square and product are elementwise. Then `dense_backward(x, weights, output, upstream)` returns the following derivatives in order.

$$
\frac{\partial L}{\partial X}=W^T D, \qquad
\frac{\partial L}{\partial W}=DX^T, \qquad
\frac{\partial L}{\partial b}=\sum_{i=1}^{m}D_{:,i}.
$$

Every sample uses the same bias, so its contributions add up. The bias gradient keeps its column shape. For a mean loss, the loss derivative already contains the factor $1/m$. Dividing again here would shrink the gradients at every layer.

### Design choices and trade-offs

- The layer uses two NumPy functions. Reusing the forward output saves recomputing tanh and keeps the formulas visible. The caller must retain the matching inputs, weights and output until backpropagation.
- We use tanh because it is smooth. ReLU has a kink at zero and is linear on either side, which can make Taylor error plots hard to interpret.
- The direct Jacobian transpose check uses only the backward operation needed for training. Each plot covers one direction, so we also test every coordinate on small examples.

### Verification

The [Jacobian experiment](experiments/jacobian_check.py) uses seed 42, three inputs, four outputs and eight samples. For each argument $a$ in $X,W,b$, hold the other two fixed. Choose a unit direction $d$ and project the output change onto a fixed upstream matrix $G$ using the sum of elementwise products.

$$
\Delta = \langle G, f(a+\epsilon d)-f(a)\rangle, \qquad
E_0=|\Delta|, \qquad E_1=|\Delta-\epsilon\langle J_a^T G,d\rangle|.
$$

We use the Part I sequence $\epsilon_k=0.1\cdot 2^{-k}$ for $k=1,\ldots,8$. Each halving should leave approximately half the change and one quarter of the first-order remainder. All seven transitions passed the 5% relative tolerance for both ratios in all three plots.

| Variable | First-order error at k = 1 | First-order error at k = 8 |
| --- | ---: | ---: |
| Input | 1.0362e-4 | 6.3452e-9 |
| Weights | 2.2627e-4 | 1.3335e-8 |
| Bias | 1.7298e-3 | 1.0579e-7 |

![Jacobian transpose checks for the input, weights and bias](results/dense_jacobian_check.png)

The [five new tests](tests/test_layers.py) cover hand-calculated forward and backward examples, central differences for all entries with batch sizes 1 and 5, invalid shapes and convergence rates. The central differences use step 1e-5, relative tolerance 1e-6 and absolute tolerance 1e-9. All 20 tests passed, including the 15 Part I tests.

### Reproduce and review

```powershell
.\.venv\Scripts\python.exe -m unittest discover -v
.\.venv\Scripts\python.exe -m part2.experiments.jacobian_check
```

Task 1 is ready for review. Task 2 will introduce the residual block and its skip connection. No network training has started.

## 2026-12-15 — Task 1 discussion

**What are forward propagation, tanh and backward propagation?**

- Forward propagation computes the output of each layer using its current weights and biases. Each layer passes its output to the next. In the complete classifier, softmax will turn the final scores into class probabilities.
- The activation function tanh maps each weighted sum into the interval $(-1,1)$. Its curved shape lets the network learn nonlinear relationships such as the spirals in SwissRoll. Stacking weighted sums and biases alone would still give a single affine transformation.
- Backward propagation uses the chain rule to calculate how sensitive the loss is to each weight, bias and input. Each layer passes the input derivative back to the preceding layer. The optimizer uses the parameter derivatives to update the weights and biases.

### One neuron, one sample

We ran this example through the Task 1 functions. With $x=2$, $w=0.5$ and $b=0$, the forward pass gives $z=wx+b=1$ and $y=\tanh(1)\approx0.7616$. For illustration, use target 1 and squared loss $L=(y-1)^2/2$. The project classifier uses softmax cross-entropy.

The upstream derivative is $y-1\approx-0.2384$. Multiplying by the local slope $1-y^2\approx0.4200$ gives $\partial L/\partial z\approx-0.1001$. Multiplying this by $x$ gives the weight derivative $-0.2002$, multiplying by $w$ gives the input derivative $-0.0501$, and the bias derivative is $-0.1001$.

One illustrative SGD step with learning rate 0.1 increases the weight to 0.5200 and bias to 0.0100. The next forward pass gives 0.7818, closer to the target. The loss falls from 0.0284 to 0.0238.

### Where do the samples, inputs and weights come from?

We chose the scalar values above by hand to make the arithmetic easy. The Jacobian experiment generates synthetic values using NumPy seed 42. The SwissRoll training data come from the supplied MATLAB file. We inspected both the experiment arrays and the first columns of the dataset.

- One sample is one example. The first SwissRoll training point is approximately (-0.027, 0.007), with label [1, 0]. The two coordinates are features of the same point. The input array Yt has 2 rows and 20,000 columns. Each column of Ct gives the corresponding label.
- For Task 1 we chose 8 synthetic samples with 3 features each and a layer with 4 neurons. Distinct dimensions help reveal swapped axes. X has shape (3, 8), W has shape (4, 3), and b has shape (4, 1). We drew them from zero-mean normal distributions with standard deviations 1, 0.5 and 0.2, respectively.
- Each neuron has one row of weights and one bias shared across all samples. The first synthetic input is approximately [0.305, -0.017, 0.369]. The four neurons produce [0.013, -0.036, 0.070, 0.206] for this input. The complete output has shape (4, 8).
- The experiment checks derivatives at these values. In training, the first layer takes its inputs from the data, later layers take the preceding outputs, and the optimizer adjusts the weights and biases.

### How does the Jacobian test differ from the Part I gradient test?

Both tests ask whether a derivative predicts the change from a small perturbation. The [Part I gradient test](../part1/experiments/gradient_check.py) perturbs the softmax weights, including the bias row, and measures the change in one scalar loss. The [Task 1 test](experiments/jacobian_check.py) checks a layer with 32 output values (4 neurons across 8 samples). Flattening the arrays, the Jacobian with respect to the 12 weights would have 32 rows and 12 columns.

We test the transposed Jacobian directly. A fixed random matrix $G$ stands in for the derivative arriving from the next layer. The weighted sum $s=\sum_{i,j}G_{ij}Y_{ij}$ is a scalar. Its derivative with respect to any argument $a$ is $J_a^T G$ after flattening. This is precisely what the backward pass computes, so the Part I gradient test applies to this weighted sum. We test $X$, $W$ and $b$ separately and supplement the directional plots with central differences.

Both tests expect the uncorrected change to roughly halve and the first-order remainder to roughly quarter when the step halves. In Task 3 the whole network ends with one loss, so we will use a gradient test again.

### Does the Jacobian come from having multiple layers?

Even one layer with three inputs and four outputs has a 4 × 3 input Jacobian for one sample. Each row is the gradient of one output with respect to the three inputs, written as a row. Full connectivity means that each input can influence all four outputs of that same sample. Changing one sample's input leaves the other samples' outputs unchanged in this layer. Changing a shared weight can affect all samples.

For a scalar loss, backpropagation combines the four paths into each input using the chain rule. For example, $\partial L/\partial x_1 = \sum_{j=1}^4 (\partial L/\partial y_j)(\partial y_j/\partial x_1)$. The result for one sample is a single three-component input gradient. More layers mean repeating this operation.

### Did Part I use a gradient because each neuron had only one input?

Each SwissRoll class score used both coordinates and its own bias. For one point, the two scores became two probabilities. If the correct class was the first and its predicted probability was 0.8, the cross-entropy was $-\log(0.8)\approx 0.223$. We averaged these losses over the batch. The result was one scalar with six derivatives, one per entry of the 3 × 2 weight matrix including biases.

Softmax itself has a Jacobian. Combining it with cross-entropy simplifies the derivative with respect to the scores to the probabilities minus the targets, divided by the sample count. Part I used that formula directly and tested the entire scalar loss. Task 1 tests the layer on its own, before a loss has been applied.

## 2026-12-15 - Repository organization

**How can we keep the Part 1 work accessible while starting Part 2?** We grouped each assignment's experiments, tests and results under its own directory. The [Part 1 index](../part1/README.md) connects each experiment to its figures and data. The two original study guides are in [part1/guides](../part1/guides/). We kept one copy of the datasets and moved the softmax, optimizer and inspection tool into [shared](../shared/).

The trade-off is a change in module paths. Run commands from the repository root using the examples in the [README](../README.md). Default paths now resolve relative to each package, so the two assignments write to separate results folders. The explicit learning-rate comparison output option still accepts a caller-supplied path.

All 20 tests passed after the move. The inspection tool validated the three datasets, and all nine experiment modules imported successfully. We regenerated the softmax gradient plot, both least-squares plots and the dense layer Jacobian plot in a temporary directory. All four matched the stored images byte for byte. A sandbox permission error interrupted the first temporary run, which succeeded on retry. We kept the saved training runs intact.
