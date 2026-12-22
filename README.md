# Confined Braid Walk: Exact Relaxation Spectra of Coarse-Grained Markov Chains on Trees and Braid Groups

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A system that acts over many steps is often summarized by a single number,
such as how many steps it has completed. That number can settle long before
the system has forgotten how it got there: two histories with the same
progress may still lead to different futures.

This repository computes that effect exactly. It builds random walks on trees
and on finite balls of the braid groups B3 and B4, measures how long the full
state takes to forget its starting point, and compares that with how long the
summary takes. In the largest braid example the summary settles 247 times too
early.

## Install

```
git clone https://github.com/wind-whispered/Confined-Braid-Walk.git
cd Confined-Braid-Walk
python -m pip install -e .
```

Python 3.11 or later.

## Code demo

Each block reproduces one step of the argument in the paper. The values in the
comments are what the code returns.

```python
from math import log
import numpy as np
from braidwalk import (layered_full_gap, layered_radial_gap, layered_hardy_bounds,
                       enumerate_braid_ball, braid_spectral_summary, check_b3_compact_key)

tree = lambda M: [6] + [5] * (M - 1)    # root degree 6, then 5 children per vertex
h = log(5)                              # growth rate of the tree
```

**1. Depth equilibrates; the state does not.** The slowest mode of the walk is
the contrast between the subtrees at the root, which has zero mean at every depth.

```python
alpha = h - 0.45                        # walk biased away from the root
g_full = layered_full_gap(tree(48), alpha)        # 6.1214e-12
g_depth = layered_radial_gap(tree(48), alpha)
g_depth / g_full                                  # 8.03e+08
```

**2. A factor-four bound.** A two-sided Hardy bound pins the gap from both
sides, at depths where no eigensolver can resolve it.

```python
B, lower, upper = layered_hardy_bounds(tree(48), alpha)
lower <= g_full <= upper                # True: 1.53e-12 <= 6.12e-12 <= 6.12e-12
layered_hardy_bounds(tree(128), alpha)[1:]        # (3.55e-28, 1.42e-27)
```

**3. Three regimes.** The gap stays constant, decays as a power, or decays
exponentially with depth, according to the sign of the bias.

```python
gaps = lambda offset, depths: np.array([layered_full_gap(tree(M), h + offset) for M in depths])
deep = [16, 24, 32, 48, 64, 96, 128]

gaps(+0.45, [16, 128])                                         # inward:   0.0042, 0.0029
np.polyfit(np.log(deep), np.log(gaps(0.0, deep)), 1)[0]        # balanced: -1.975
np.polyfit(deep[:4], np.log(gaps(-0.45, deep[:4])), 1)[0]      # outward:  -0.450 per level
```

**4. A stationary histogram hides decaying memory.** Start with depth at its
stationary law and all mass in one root branch. The depth histogram never
moves; the branch contrast decays at the rate set by the spectral gap.

```python
from braidwalk.layered_tree import (layered_first_branch_transition_matrix,
                                    layered_branch_biased_initial, layered_branch_contrast)

P = layered_first_branch_transition_matrix(tree(7), alpha)
state = layered_branch_biased_initial(tree(7), alpha)
contrast = layered_branch_contrast(tree(7))

state @ contrast                        # 0.987 at the start
for _ in range(4000):
    state = state @ P
state @ contrast                        # 0.044 after 4,000 steps
1 / layered_full_gap(tree(7), alpha)    # 1,289 steps: the relaxation time
```

**5. Braid relations leave the slow mode in place.** In braid groups distinct
operation sequences merge into one state. Word length still settles too early,
and the slow mode has zero mean on every shell of word length.

```python
ball = enumerate_braid_ball(4, 8, "artin")                     # 50,581 elements of B4
shells = np.bincount(ball.depths)
h4 = np.polyfit(range(5, 9), np.log(shells[5:9]), 1)[0]        # 1.1440, finite-size growth rate
s = braid_spectral_summary(ball, cap=8, alpha=h4 - 0.40)

s.shell_projected_gap / s.full_gap      # 24.48
s.slow_shell_fraction                   # 1.7e-26

ball = enumerate_braid_ball(3, 14, "artin")                    # 188,217 elements of B3
s = braid_spectral_summary(ball, cap=14, alpha=log(2) - 0.40)  # takes several minutes
s.shell_projected_gap / s.full_gap      # 247.28
```

**6. Controls.** The separation survives a different boundary rule, and the
matrix representation of B3 agrees with an independent faithful one.

```python
s = braid_spectral_summary(ball, cap=12, alpha=log(2) - 0.40, boundary_rule="induced-neighbour")
s.shell_projected_gap / s.full_gap      # 128.89, against 129.10 with the default rule
check_b3_compact_key(8)["status"]       # 'pass' on 2,589 elements
```

## Playground

*Coarse complexity hides long-lived memory* is an interactive figure of the
three models: the tree and the braid groups on three and four strands. It is
one page with no installation, separate from the code above. Nothing in it
moves by itself; the reader holds the clock.

- **Walk.** Nine hundred walkers start with the summary at equilibrium and
  everything else on one side. Drag the clock: the summary stays at rest
  while the imbalance drains at the true rate.
- **Mode.** The slow mode, drawn on the graph. It cancels at every depth,
  so it is orthogonal to every function of depth.
- **Cut.** On the tree, resistance times stationary mass at each cut, and the
  two-sided Hardy bound that fixes the relaxation time within a factor of four.

[![Playground](playground/preview.gif)](https://wind-whispered.github.io/Confined-Braid-Walk/playground/)

Live at <https://wind-whispered.github.io/Confined-Braid-Walk/playground/>, or
open `playground/index.html` in a browser.

## Reproduce

```
python reproduce.py                         # tables and figures from source, then verification
python scripts/run_all.py --skip-figures    # tables only, about 15 minutes
python reproduce.py --mode verify           # compare results/tables with reference_data/tables
python reproduce.py --mode figures          # redraw the figures from the reference tables
```

Figures need the Arial font; tables do not. Output goes to `results/`.

## Machine learning models

Machine learning models are trained on the walk as a stream of observations: a
decoder-only Transformer, a GRU, an LSTM and a recurrent state that carries
only `d` numbers.
Everything they are compared with is computed exactly from the chain.

```
pip install torch
python run_learned_memory.py all --scale tiny --out check_tiny                        # one minute: does everything run?
python run_learned_memory.py all --scale full --seeds 0 1 2 3 4 --out learning_full   # GPU; restart with the same line to resume
python make_figures.py --only Fig3,Fig4 --tables-dir learning_full
```

`--scale small` fits a CPU. The tables are `l2_*.csv`; the five-seed run at
`--scale full` (one NVIDIA RTX 3090 Ti) is in `reference_data/learning`, and
`python make_figures.py --only Fig3,Fig4` redraws both figures from it.

## LLM agents

Three language models (GPT-6.3 Astra, DeepSeek-V4.1-Flash, Qwen4-35B-A3B)
track the same walk cast as a long-horizon task: its stage is the depth, and
the choice made on entering each stage stays in force until the task falls
back below it. They answer through the same tool calls; only the part of the
interaction history in their context differs. The Bayes error of a finite
context is computed from the chain.

```
pip install requests
python run_agent_memory.py plan                 # numbers of calls and bounds on the cost; nothing is sent
python test_agent_api.py                        # a few minutes with one real model (set MODEL and the key at its top)
python run_agent_memory.py run --models gpt
python run_agent_memory.py run --models deepseek qwen --match gpt
python make_figures.py --only Fig5,Fig6,SuppFig12
```

Keys are read from `OPENAI_API_KEY`, `DEEPSEEK_API_KEY` and `QWEN_API_KEY`, or
from a text file `agent_api.txt` next to the script (a line naming the model,
then a line with its key); they are never written or printed. Each model has a
spending limit and a run continues from where it stopped. Model names,
endpoints, prices and limits can be changed in `agent_models.json`. The tables
are `l3_*.csv` in `reference_data/agents`, which also holds the answers of the
three models (`l3_raw_*.jsonl`);
`python run_agent_memory.py collect` rebuilds the tables from them.

## Citation

Y. Cai and Z. Li, *Relaxation times of hidden memory from solvable random walks to language-model agents* (2026).
