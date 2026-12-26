# LLM Surgery Lab

## Beyond Straight Segments in Prompt Geometry

**Pullback Fisher Geodesics, Sensitivity Ridges, and a Guardrail Against Quadrature Tunneling**

Research note by **Habib Bayo** — December 2026.

**Live page:** https://bayohabib.github.io/llm-surgery-lab/

**Primer:** [Differential Geometry for LLMs](https://bayohabib.github.io/llm-surgery-lab/geometry-primer.html)
— an introduction to manifolds, metrics, Fisher information, pullbacks,
geodesics and curvature, and their role in prompt geometry.

Companion note to *Prompt Geometry: Pullback Fisher Metrics for LLM
Interpretability* (Cavanagh et al., arXiv:2611.37472). Instead of integrating
the pullback Fisher–Rao metric along the straight Euclidean segment between
token-aligned prompt embeddings, this note optimizes the curve itself
(discrete Ritz–Galerkin geodesic estimation on the regularized metric) and
audits what changes — including where the numerical method breaks.

## Key results

| Finding | Result |
| --- | --- |
| GPT-2 geodesic alignment (n = 75 pairs) | Spearman ρ = **+0.998** with symmetric KL, vs +0.914 for the straight segment and +1.000 for the exact Fisher–Rao distance |
| Fidelity to the exact bound | Median `d_geo / d_FR` = **1.045** (72/75 pairs ≥ 1) |
| Ridge flattening | Median speed-profile CV drops **81.3%**; spherical slerp explains only +1.4% of the gain in median |
| Qwen3-0.6B failure mode (n = 56, N = 8) | **Quadrature tunneling**: the optimizer hides speed walls between evaluation nodes; all 56 pairs violate the 1-Lipschitz bound at N = 8 (median ratio ≈ 0.45) |
| Guardrail | `d_geo / d_FR ≥ 1`, plus stability under fine-grid re-evaluation (N_eval > N), catches every tunneling case in the 16 model–pair diagnostics |

## Read this before citing the headline number

On GPT-2 the optimized geodesic nearly realizes the exact Fisher–Rao bound
(`d_geo ≈ d_FR ≈ √(2·KL_sym)`), so the near-perfect correlation with KL is
largely a consequence of that bound, not an independent geometric discovery.
The non-circular signal is the *excess* of the straight segment over the
geodesic — the sensitivity ridge between two prompts — and the methodological
guardrail that exposes quadrature tunneling on Qwen3-0.6B.

Other caveats: the prompt pairs are a synthetic, banking-domain set built for
this audit (families are our labels, not external ground truth); some optima
sit at the iteration cap, so individual `d_geo` values are upper bounds; the
Qwen3-0.6B N = 8 geodesics are invalid as distances and are reported only as
a numerical failure mode.

## Repository contents

- [`index.html`](index.html) — the interactive research page (GitHub Pages).
- [`geometry-primer.html`](geometry-primer.html) — primer page: differential
  geometry concepts and their link to LLMs (GitHub Pages).
- [`data/gpt2_v3_results.csv`](data/gpt2_v3_results.csv) — GPT-2, 75 pairs
  (5 families, including the Euclidean-matched random control).
- [`data/qwen3_0.6b_results.csv`](data/qwen3_0.6b_results.csv) — Qwen3-0.6B,
  56 pairs at N = 8 (tunneling regime; see caveats).
- [`data/gpt2_quadrature_diagnostic.csv`](data/gpt2_quadrature_diagnostic.csv)
  and [`data/qwen3_quadrature_diagnostic.csv`](data/qwen3_quadrature_diagnostic.csv)
  — frozen-curve re-evaluation at N_eval ∈ {8, 16, 32, 64} on 8 diagnostic pairs.
- [`data/gpt2_sectional_curvature.csv`](data/gpt2_sectional_curvature.csv) —
  Track 2 pilot: horizontal sectional curvature estimates (Gauss + O'Neill)
  on GPT-2.
- [`notebooks/`](notebooks/) — executed notebooks (code + outputs) behind
  every number above, run on Colab T4, 2026-12-26:
  1. [`01_gpt2_geodesics_v3.ipynb`](notebooks/01_gpt2_geodesics_v3.ipynb) —
     GPT-2, 75 pairs, the three control locks (slerp, ridge anatomy,
     Fisher–Rao bound + random-matched control).
  2. [`02_qwen3_geodesics.ipynb`](notebooks/02_qwen3_geodesics.ipynb) —
     Qwen3-0.6B, 56 pairs, same protocol (tunneling regime).
  3. [`03_qwen3_quadrature_diagnostic.ipynb`](notebooks/03_qwen3_quadrature_diagnostic.ipynb)
     and [`04_gpt2_quadrature_diagnostic.ipynb`](notebooks/04_gpt2_quadrature_diagnostic.ipynb)
     — frozen-curve re-evaluation at N_eval ∈ {8, 16, 32, 64}.
  4. [`05_gpt2_sectional_curvature.ipynb`](notebooks/05_gpt2_sectional_curvature.ipynb)
     — Track 2 curvature estimator (Gauss + O'Neill), toy-model unit test
     and finite-holonomy validation included.

## Next direction

Track 2 estimates the intrinsic horizontal sectional curvature
`K_X(u, v) = ¼ + K_Gauss(ū, v̄) − ¾‖𝒱[X, Y]‖²` directly, via randomized SVD,
float64 re-orthogonalization, Tikhonov filtering, and finite holonomy loops.

## Citation

```bibtex
@misc{llmsurgerylab2026geodesics,
  title  = {Beyond Straight Segments in Prompt Geometry: Pullback Fisher
            Geodesics, Sensitivity Ridges, and a Guardrail Against
            Quadrature Tunneling},
  author = {Bayo, Habib},
  year   = {2026},
  month  = {December},
  note   = {LLM Surgery Lab research note, companion to Prompt Geometry
            (arXiv:2611.37472)},
  url    = {https://bayohabib.github.io/llm-surgery-lab/}
}
```
