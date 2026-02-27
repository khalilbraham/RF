# Mirror Riemannian Flow Matching for Strictly Constrained Spectral Graph Generation

This repository contains a research-grade prototype of the paper blueprint you described, with an emphasis on:

- exact continuous-domain validity under degree (valency) constraints via a mirror barrier,
- flow matching in an unconstrained dual space,
- a terminal capacity-constrained projection to discrete adjacency matrices,
- a reproducible evaluation pipeline.

## Key Modeling Choice (Gauge-Fixed Spectral Manifold)

Instead of optimizing over eigenvectors/eigenvalues directly with Stiefel gauge ambiguity, this implementation uses the **reduced Laplacian chart**:

- Let `Q in R^{N x (N-1)}` be an orthonormal basis of `1^perp`.
- Any connected graph Laplacian `L` with `L 1 = 0` corresponds to a unique SPD matrix:
  - `S = Q^T L Q in SPD(N-1)`
- Recover `L` via:
  - `L = Q S Q^T`

This is equivalent to the spectral manifold modulo orthogonal gauge, and is much better behaved numerically for mirror maps and Newton inversion.

## Mirror Map

For a max-valency vector `v`, define

`Phi(S) = -mu log det(S) - sum_i log(v_i + margin - [Q S Q^T]_{ii})`

Domain:

- `S` is SPD
- node degrees `diag(QSQ^T) < v + margin`

The mirror map is the Euclidean gradient in the reduced chart:

`z = grad Phi(S)`

Because `Phi` is a Legendre-type barrier on this domain, the inverse map `S = (grad Phi)^{-1}(z)` is solved uniquely via damped Newton on:

`min_S Phi(S) - <z, S>`

## What Is Implemented

- `mirror_rfm_graph.geometry`
  - reduced Laplacian chart, `svec/smat`, constraint diagnostics
  - barrier mirror map + Newton inverse
- `mirror_rfm_graph.data`
  - synthetic connected degree-bounded graph generator and dataset builder
- `mirror_rfm_graph.models`
  - time-conditioned dual vector field (flow matching)
- `mirror_rfm_graph.training`
  - Euclidean flow matching objective and trainer
- `mirror_rfm_graph.projection`
  - entropic Sinkhorn-style capacity projection + greedy feasible rounding
- `mirror_rfm_graph.eval`
  - validity, spectral fidelity, graph statistics, MMD, projection distortion
- `scripts/`
  - train, sample, evaluate

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Quick Start

Train on a synthetic bounded-degree dataset:

```bash
python scripts/train_synthetic.py --output-dir runs/mirror_rfm_demo
```

Sample graphs:

```bash
python scripts/sample_graphs.py --checkpoint runs/mirror_rfm_demo/checkpoint.pt --num-samples 128
```

Evaluate:

```bash
python scripts/evaluate_model.py --checkpoint runs/mirror_rfm_demo/checkpoint.pt --num-samples 256
```

## Notes / Research Extensions

- The vector field is implemented as a strong baseline MLP in dual coordinates. A graph-conditioned/equivariant vector field can be dropped in without changing the mirror machinery.
- The terminal projection is implemented as an entropic capacity-projection relaxation plus greedy rounding. This is practical and constraint-safe, but not the exact combinatorial optimum b-matching solver.
- For real molecular datasets, additional chemistry constraints (bond types, atom typing, connectedness, aromaticity, valence parity) should be enforced in the terminal projection stage.
