# Reproducing Figure 4A of SpaRCe

A from-scratch NumPy reproduction of Figure 4A from the SpaRCe paper (sparse reservoir computing). Several read-outs are trained on the same echo state network (ESN) to classify sequences of fruit-fly odours. The figure compares how quickly each read-out learns:

- a plain linear read-out (ESN)
- the linear read-out with an L1 or L2 penalty
- a hidden layer trained by backpropagation (30 or 100 units)
- **SpaRCe**: per-neuron thresholds (a fixed percentile plus a learned offset) before a linear read-out

![Reproduced Figure 4A](figure4a.png)

## Result

Single seed, 1,000,000 minibatches of 20 sequences. "Final" values are averaged over the last 10 evaluations (the last 10,000 minibatches).

| Read-out | Trainable parameters | First reaches 100% test accuracy | Final accuracy | Final RMSE |
|---|---|---|---|---|
| ESN | 2,002 | Never | 0.738 | 0.432 |
| ESN + L1 | 2,002 | Never | 0.728 | 0.437 |
| ESN + L2 | 2,002 | Never | 0.737 | 0.432 |
| ESN + SpaRCe, P50 | 3,002 | 72,000 minibatches | 1.000 | 0.127 |
| ESN + SpaRCe, P90 | 3,002 | 590,000 minibatches | 1.000 | 0.145 |
| ESN + hidden layer, 100 units | 100,302 | 111,000 minibatches | 1.000 | 0.077 |
| ESN + hidden layer, 30 units | 30,092 | 314,000 minibatches | 1.000 | 0.122 |

**SpaRCe with P50 solves the task fastest, with about 3% of the parameters of the 100-unit hidden layer.** The plain linear read-out, with or without regularisation, plateaus at around 74%. This matches the paper's main claim. SpaRCe P50 keeps about 50% of neurons active throughout training.

## Setup

Requires Python 3.14. The odour data come from the `drosolf` package.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## Running it

Run from the project folder, in this order:

```bash
python sequences.py      # builds the 192 labelled sequences -> sequences.npz
python tune_lambda.py    # optional: picks L1/L2 strengths -> lambdas.npz
python train.py          # trains all read-outs -> results.npz
python plot.py           # draws figure4a.png and prints a summary table
```

`train.py` defaults to 5 seeds × 300,000 minibatches. To match the figure, run `python train.py --seeds 1 --batches 1000000`. For a quick test, run `python train.py --seeds 1 --batches 2000`. Without `lambdas.npz`, it uses λ = 1e-4 for both L1 and L2.

These scripts are standalone checks:

| Script | What it checks | Output |
|---|---|---|
| `inputs.py` | Example inputs and the noise level | `example_inputs.png` |
| `reservoir.py` | Spectral radius, separation of sequences, fading memory | `step4_reservoir.png` |
| `models.py` | Parameter counts, numerical gradient check, short training run | printed |
| `check_separable.py` | Best accuracy any linear read-out can reach, by ridge regression | printed |

## How it works

| File | Role |
|---|---|
| `data.py` | Loads each odour's response (firing rate per glomerulus) from `drosolf` |
| `sequences.py` | Builds 192 sequences of 3 odours in 2 classes. Each base sequence has "twins" that change one odour and flip the label, so every position matters. |
| `inputs.py` | Holds each odour for 10 steps (dt = 0.01 s) and adds multiplicative noise (σ = 0.3), redrawn on every presentation |
| `reservoir.py` | 1000-neuron leaky ReLU ESN: sparse Erdős–Rényi recurrent weights (p = 0.001), spectral radius 0.95, leak rate 0.1, each neuron fed by 7 glomeruli with lognormal weights |
| `models.py` | The read-outs, trained by SGD on mean squared error, with hand-derived gradients |
| `train.py` | Trains every read-out on the same minibatches and evaluates them on a fixed noisy test set every 1000 minibatches |
| `tune_lambda.py` | Grid search for the L1/L2 penalty strength on a separate reservoir |
| `plot.py` | Plots accuracy and RMSE curves. Dots mark the point where each read-out first reaches 100% accuracy. |

## Assumptions and deviations from the paper

The paper leaves several details unspecified.

- **Sequence generation:** my reading of Appendix 5.5 gives 8 sequences per round, over 24 rounds. The paper doesn't state the number of classes; I used 2 because that matches its parameter counts.
- **Noise:** not clipped, so about 0.04% of inputs become negative.
- **Input gain:** inputs are scaled to 0–3 (`INPUT_GAIN` in `train.py`). The paper doesn't give a normalisation; I chose this value by matching the paper's curves.
- **Learning rates:**
  - The ESN read-outs use η = 2e-5, because the Table 1 value diverged.
  - The hidden layers use η = 2e-4.
  - SpaRCe uses η_W = 2e-3 and η_θ = 2e-4, from Table 1.
- **Hidden layer:** ReLU units with He initialisation.
- **L1/L2 strength:** λ = 1e-4. The reported run did not use `tune_lambda.py`.

## Known limitations

- The current figure comes from **one seed**, so the shaded mean ± SD bands are empty. Run `train.py` with `--seeds 5` to get proper error bands.
- ESN + L2 is trained and reported in the table above, but not plotted.
- The L1/L2 strengths are untuned defaults.
- The results have not yet been checked at other input gains.

**Claude was used in the preparation for this project and for parts of the implementation. Read [ai_declaration.txt](ai_declaration.txt) for more detail.
