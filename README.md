# LLM Surgery Lab

**Beyond Straight Segments in Prompt Geometry** — a two-track differential-geometric study of LLM prompt space: variational pullback Fisher geodesics, quadrature tunneling, and Gauss + O'Neill horizontal sectional curvature with finite holonomy verification in frozen Transformers (GPT-2 and Qwen3-0.6B).

🌐 **Live site:** https://bayohabib.github.io/llm-surgery-lab/
📐 **Primer:** [Differential Geometry for LLMs](https://bayohabib.github.io/llm-surgery-lab/geometry-primer.html)
📦 **Repository:** https://github.com/BayoHabib/llm-surgery-lab

## [Multi-token Fisher on Qwen3-0.6B](https://bayohabib.github.io/llm-surgery-lab/#multi-token)

**Exploratory update · December 27, 2026.** How well do the directions that matter for the next token describe sensitivity over 32 steps? For 79 of 80 prompts, the top-eight subspace overlapped less with the first-step subspace at 32 steps than at two. Median overlap fell from 0.671 to 0.466. Median projected effective rank rose from 6.13 at step one to 26.71 at step 32.

**Interpretation.** All horizons share an 80-dimensional basis learned at 32 steps. It may miss directions that matter early. All 20 factual prompts share a suffix absent from the other groups, so differences between groups cannot be attributed to factuality alone. The run has no correctness labels and produced no multi-token geodesics. It supports a claim about projected local sensitivity only.

- [Horizon measurements](data/qwen3_multitoken.csv) contain six rows per prompt. `sigma_1` is the square root of the largest projected Fisher eigenvalue. `eff_rank` uses the entropy of the normalized top 64 eigenvalues. `sim8` is the mean squared cosine of the eight principal angles with step one. At step 32, `R` measures the leading 32-step direction’s first-step Fisher energy relative to the maximum in the projected basis. Earlier rows leave it blank.
- [Decoding comparison](data/qwen3_decoding.csv) covers 32 prompts at steps two and 32. The step-two reference retains the 64 most probable first tokens with their original probabilities. At step 32, the median of `abs(sigma1_greedy / sigma1_mc - 1)` is 22.3%. These CSVs support reanalysis of the reported summaries. The original records lack token histories and an exact model revision.
- The [interactive results and limitations](https://bayohabib.github.io/llm-surgery-lab/#multi-token) include the projection method, sampling checks and examples. This follow-up is separate from the initial release described below.

## Priority & Provenance

| Field | Value |
|---|---|
| Project | LLM Surgery Lab (`llm-surgery-lab`) |
| Date of Initial Public Release | December 26, 2026 (`v1.0.0`) |
| Author | Habib Bayo |
| Scope | Geometric and methodological extension of *Prompt Geometry: Pullback Fisher Metrics for LLM Interpretability* (Cavanagh et al., `arXiv:2611.37472`, Nov 2026) |

### Four Timestamped Original Contributions

1. **Variational Pullback Fisher Geodesics in LLMs (Track 1)** — Ritz–Galerkin sinusoidal geodesics on the regularized metric $\tilde{g}_x = g_x + \varepsilon I$ with formal proofs (Hopf–Rinow completeness, JVP variance identity, 1-Lipschitz lower bound $d_{\mathrm{FR}} \le d_{\tilde{g}} \le \hat{d}_{\tilde{g}} \le d_{\mathrm{path}}$, $C^\infty$ smoothness of GELU/LayerNorm and SwiGLU/RMSNorm/RoPE).
2. **Discovery of Quadrature Tunneling & the 1-Lipschitz Guardrail (Track 1)** — First empirical demonstration that coarse $N=8$ geodesic optimization in stiff LLMs (Qwen3-0.6B) exploits midpoint gaps to hide sensitivity walls up to $324\times$ median speed, violating $d_{\mathrm{geo}} / \sqrt{2\,D_{\mathrm{KL}}^{\mathrm{sym}}} \ge 1$ on $56/56$ pairs (median ratio $0.452$) — and that the 1-Lipschitz guardrail $d_{\mathrm{geo}}/d_{\mathrm{FR}} \ge 1$, checked under grid refinement ($N_{\mathrm{eval}} = 8 \to 64$), separated every tunneled case from every valid control in the 8-pair audit (100% sensitivity and specificity on that audit).
3. **Gauss + O'Neill Sectional Curvature & 0.1% Finite Holonomy Verification in LLMs (Track 2)** — First computation of horizontal sectional curvature $K_{\mathcal{X}}(u,v) = \frac{1}{4} + K_{\mathrm{Gauss}}(\bar{u},\bar{v}) - \frac{3}{4}\varepsilon \|\mathcal{V}[X,Y]\|_2^2$ on frozen Transformers (GPT-2 and Qwen3-0.6B) via HMT randomized SVD ($k=64$), `float64` MGS2, second-order AD, and independent finite horizontal parallelogram holonomy matching the analytic O'Neill bracket *in norm* to **0.09%–0.10%** on Qwen3-0.6B ($\cos = +0.99997$) and **0.34%–1.57%** on GPT-2.
4. **Spectral-Leverage Mechanism & Unification of Track 1 and Track 2** — Using a mid-spectrum control plane (`spectral_56`) and Euclidean-area-normalized twist $\|\mathcal{V}[X,Y]\|_2 / (\|u\|_2 \|v\|_2)$, evidence that negative O'Neill curvature along semantic edits is driven by spectral leverage $1/(\sigma_{\mathrm{eff},u}\sigma_{\mathrm{eff},v})$ rather than anomalously twisted semantic fibers, and that Qwen3's $324\times$ speed walls stem from $\sim 10\times$ higher Jacobian stiffness ($\sigma_1 \approx 19.8$ vs $2.1$) rather than negative base curvature $K_B$.

## 2D Fisher Topography

![2D Natural-Relief Fisher Topographic Map — Riemannian area density](assets/topographic_fisher_area_nature.svg)

Natural-relief maps of the pullback Fisher metric on the principal 2D slice $(t, \alpha)$ (“Do not → Do now block”): GPT-2 ($N=8$) detours smoothly through a calm emerald valley, Qwen3-0.6B at $N=8$ tunnels straight through a diagonal sensitivity cliff that its 8 quadrature nodes straddle unseen, and Qwen3-0.6B at $N=64$ arches over the northern pass around a snow-capped Fisher peak ($\log_{10}\sqrt{\det G} > +2.0$). With $\mathrm{capture\_ratio} \in [0.581, 0.643]$, ~60% of the full high-dimensional geodesic detour lies inside this single 2D slice — see the interactive [Topography section](https://bayohabib.github.io/llm-surgery-lab/#topography) for the parallel-speed view $\log_{10} s_{\parallel}(t, \alpha)$ and a full-resolution lightbox.

## Key Results

### Track 1 — GPT-2 v3 ($n = 75$, 5 families including `random_matched`)

Spearman correlation vs symmetric KL:

| Quantity | `d_eucl` | `d_base` | `d_path` | `d_slerp` | **`d_geo`** | `d_FR` |
|---|---|---|---|---|---|---|
| Spearman | +0.308 | +0.673 | +0.914 | +0.897 | **+0.998** | +1.000 |

- Median `d_geo / d_FR = 1.045` (IQR `[1.031, 1.070]`); `CV(s)` reduced on `75/75` pairs (median `−81.3%`, mean `0.376 → 0.068`).
- `slerp` explains `+1.4%` of geodesic gain (median) and degrades energy on `49.3%` (`37/75`) of pairs.
- HC3 OLS on `rho_geo` ($n=75, R^2=0.233$, ref=`random_matched`): `d_eucl = +0.0761 (p=0.0001)`, `known_fragile = +0.1821 (p=0.0031)`, `adversarial = +0.0980 (p=0.0484)`; paired Wilcoxon ($n=11$, $|\Delta d_{\mathrm{eucl}}| < 0.2$): `p = 0.6377`.

> **Caveat (partial circularity).** The near-perfect `d_geo`–KL correlation (+0.998) is not an independent geometric discovery: the exact Fisher–Rao bound `d_FR` already correlates at +1.000 with symmetric KL on this set, and the optimized pullback geodesic nearly saturates that bound (median ratio 1.045). The potentially non-circular signal is the ridge topography traversed by the straight segment (`rho_geo`), not the geodesic distance itself.

### Track 1 — Qwen3-0.6B ($n = 56$) & Quadrature Audit ($N_{\mathrm{eval}} \in \{8, 16, 32, 64\}$, 8 pairs)

- Qwen3 $N=8$: `56/56` violate `d_geo / sqrt(2*sKL) >= 1` (median `0.452`). At $N_{\mathrm{eval}}=64$: `8/8` jump to `1.465×–12.698×`, `7/8` flip `rho_geo` negative (down to `−3.558`), speed walls reach `55.44` (`135×` med) and `65.27` (`324×` med).
- GPT-2 $N_{\mathrm{eval}}=64$: `7/8` valid pairs stay converged (`1.033–1.153`); only Pair 5 (`0.966` at $N=8$) drifts (`1.959`).

### Track 2 — Gauss + O'Neill Curvature (12 prompts × planes)

**GPT-2** ($V = 50\,257$, $\sigma_1 \in [1.24, 3.80]$, `eff_rank` `5.4–12.2`):

| Plane | $K_{\mathrm{Gauss}}$ med | $K_B$ med | O'Neill ($\varepsilon=1$) med | $K_{\mathcal{X}}$ med |
|---|---|---|---|---|
| `spectral_12` | −0.0484 | +0.2016 (`12/12 > 0`) | 0.0361 | +0.1431 (`10/12 > 0`) |
| `semantic_edits` | −0.1548 | +0.0952 (`10/12 > 0`) | 6.8920 | −6.7372 (`12/12 < 0`) |

- Finite holonomy ($\delta = 5\times 10^{-3}$): `stable` `cos = +0.9967, norm_ratio = 1.0034`; `known_fragile` `cos = +0.9902, norm_ratio = 1.0157`.

**Qwen3-0.6B** ($V = 151\,936$, $\sigma_1$ med `19.81` up to `54.46`, `eff_rank` med `8.60`, HMT $k=64$ med error `6.2%`):

| Plane | $n$ | $K_{\mathrm{Gauss}}$ | $K_B$ | O'Neill | `bracket_eucl_scaled` | $K_{\mathcal{X}}$ |
|---|---|---|---|---|---|---|
| `spectral_12` | 12 | -0.0243 | +0.2257 | 0.0024 | 14.43 | +0.2224 |
| `spectral_56` | 12 | -0.0447 | +0.2053 | 0.0676 | 11.37 | +0.1197 |
| `semantic_edits` | 11 | -0.0941 | +0.1559 | 0.2238 | 7.82 | -0.0827 (`6/11 < 0`) |

- $K_{\mathcal{X}}^{(\varepsilon=10^{-4})} = +0.1558$ (`11/11 > 0`) on `semantic_edits`.
- Richardson cross-check (`h = 0.05`, `float32`): `−0.027517` vs AD `−0.027594` (`0.28%` gap).
- Finite holonomy ($\delta = 2\times 10^{-3}$): `stable` `cos = +0.99997, norm_ratio = 1.00103`; `known_fragile` `cos = +0.99995, norm_ratio = 1.00093`.

## Literature Positioning

| Work | Relation to this project |
|---|---|
| Cavanagh et al. (2026), *Prompt Geometry* ([arXiv:2611.37472](https://arxiv.org/abs/2611.37472)) | Direct predecessor: pullback Fisher metric on prompt embeddings. This project extends it variationally (geodesics), methodologically (quadrature guardrail), and curvature-wise (Gauss + O'Neill). |
| Arvanitidis, Hansen & Hauberg (2018, 2021); Shao et al. (2018) | Pullback metrics and geodesics in deep latent spaces — the geometric template, here transplanted from generative latents to frozen LLM prompt space. |
| Karakida, Akaho & Amari (AISTATS 2019, [arXiv:1806.01316](https://arxiv.org/abs/1806.01316)) | Universal low-rank Fisher spectrum — consistent with the low effective rank (`eff_rank` med `8.60` on Qwen3) measured here. |
| Park, Choe & Veitch (ICML 2024, [arXiv:2311.03658](https://arxiv.org/abs/2311.03658)); Engels et al. (2024, [arXiv:2405.14860](https://arxiv.org/abs/2405.14860)) | Linear vs curved LLM features — our near-spherical horizontal curvature ($K_{\mathcal{X}} = +0.2224$ on Qwen3 `spectral_12`) quantifies the "curved" side in the output-distribution geometry. |
| Sclar et al. (ICLR 2024, [arXiv:2310.11324](https://arxiv.org/abs/2310.11324)) | Prompt formatting sensitivity — the empirical phenomenon whose geometric mechanism (Fisher ridge between prompts) Track 1 measures. |
| *Riemannian-Manifold Steering* ([arXiv:2605.24942](https://arxiv.org/abs/2605.24942), Jun 2026); *Curved Geometry in LLM Persona Representations* ([arXiv:2609.34571](https://arxiv.org/abs/2609.34571), Sep 2026) | Concurrent curved-geometry LLM work; distinguished here by exact Fisher–Rao guardrails, quadrature audit, and holonomy-verified O'Neill curvature. |
| O'Neill (1966, 1967) | Riemannian submersions — source of the curvature decomposition $K_{\mathcal{X}} = \frac{1}{4} + K_{\mathrm{Gauss}} - \frac{3}{4}\varepsilon \|\mathcal{V}[X,Y]\|_2^2$ computed here. |

## Reproducibility & Artifacts

- [x] Executed notebooks in `notebooks/` (01 GPT-2 geodesics v3, 02 Qwen3 geodesics, 03–04 quadrature audits, 05 GPT-2 Gauss + O'Neill curvature) with cell outputs preserved
- [x] Result CSVs in `data/` (GPT-2 v3 pairs, Qwen3 pairs, quadrature diagnostics for both models, GPT-2 sectional curvature)
- [ ] Pending upload: Qwen3 curvature notebook + curvature/holonomy CSVs, and PDF report `geodesiques_fisher_prompt_geometry.pdf` — not yet in the repository
- [x] Models frozen, `float32`, `attn_implementation="eager"` (required for nested JVP / double differentiation); basis algebra, projections, QR and MGS2 in `float64`
- [x] Geodesic protocol: $N=8$ midpoint quadrature, 3 sinusoidal Ritz modes, Adam `lr=3e-4`, 80 steps, best-$\Theta$ retention, `d_path` in RMS
- [x] Guardrail check on every reported geodesic: `d_geo / d_FR >= 1` under grid refinement $N_{\mathrm{eval}} \in \{8, 16, 32, 64\}$
- [x] Curvature protocol: HMT randomized SVD $k=64$, oversampling 12, 2 power iterations; Tikhonov filter $\lambda_{\mathrm{rel}} \in \{0, 10^{-6}, 10^{-4}, 10^{-2}\}$; exact AD for $K_{\mathrm{Gauss}}$; finite holonomy cross-check
- [x] Original tracks used seed 42. Multi-token sampling uses prompt-specific seeds and a fixed sketch seed of 12345.

## Citation

```bibtex
@misc{bayo2026llmsurgerylab,
  author       = {Bayo, Habib},
  title        = {LLM Surgery Lab: Differential-Geometric Study of LLM Prompt Space},
  year         = {2026},
  month        = {12},
  day          = {26},
  version      = {1.0.0},
  howpublished = {\url{https://github.com/BayoHabib/llm-surgery-lab}},
  note         = {Initial public release v1.0.0, December 26, 2026}
}
```

See also [`CITATION.cff`](CITATION.cff) for the native GitHub "Cite this repository" metadata.

## License

MIT — see [`LICENSE`](LICENSE).
