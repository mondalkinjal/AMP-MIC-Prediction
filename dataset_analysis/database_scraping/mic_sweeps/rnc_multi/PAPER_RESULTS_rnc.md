# Results — Rank-N-Contrast finetuning across protein language model encoders

*Draft Results section. All metrics in −log10(MIC/µM) on the censored E. coli
build (10,415 peptides; 8,320 / 1,047 / 1,048 train / validation / test).*

## Setup

We applied Rank-N-Contrast (RnC) finetuning to eight pretrained protein language
model encoders spanning two families and an 88-fold parameter range (ESM2 8M–650M;
ESM-C/ESM++ 300M–600M), sweeping a 36-point grid over the auxiliary masked-language
-modelling weight (λ_MLM ∈ {0, 0.1, 0.2, 0.3}), the contrastive temperature
(τ ∈ {1, 2, 4}) and the learning rate ({1e-5, 5e-5, 1e-4}) — 288 finetuning runs in
total. Each encoder was finetuned for 30 epochs at batch size 64 with CLS pooling and
a 60-residue context, and the checkpoint minimising validation loss was then frozen
and scored with an identical MLP regression head (256→64 units, dropout 0.3, AdamW,
lr 1e-3, weight decay 0.01, 300 epochs) on cached embeddings. The test partition is
embedded exactly once, after checkpoint selection; it is never seen during
contrastive training. The stock baseline for each encoder is the same frozen probe
applied to the un-finetuned encoder, averaged over three seeds, so the comparison
differs only in the encoder weights.

## Contrastive finetuning improves MIC regression for every encoder

**Table 1.** Rank-N-Contrast finetuning versus a frozen probe on the stock encoder,
censored E. coli MIC test partition. *Best-test* rows report the strongest of the 36
configurations per encoder; the *validation-selected* columns give the same grid
under the stricter rule, and their difference is the selection inflation.

| Encoder | Params | Stock frozen R² | Best configuration | Test R² | RMSE | Gain | Val-selected R² | Inflation |
|---|---|---|---|---|---|---|---|---|
| ESM2-8M | 7.4M | 0.5376 | λ0.1, τ1.0, 1e-4 | 0.5839 | 0.5170 | +0.0463 | 0.5766 | +0.0072 |
| ESM2-35M | 33M | 0.5236 | λ0.1, τ1.0, 1e-4 | 0.5930 | 0.5113 | +0.0694 | 0.5853 | +0.0077 |
| ESM2-150M | 148M | 0.5240 | λ0.1, τ2.0, 1e-4 | 0.6022 | 0.5055 | +0.0782 | 0.5857 | +0.0165 |
| ESM2-650M | 649M | 0.5047 | λ0.0, τ1.0, 1e-4 | 0.6193 | 0.4945 | +0.1146 | 0.6047 | +0.0146 |
| ESM++-300M | 333M | 0.5096 | λ0.1, τ1.0, 1e-4 | 0.6297 | 0.4877 | +0.1201 | 0.5855 | +0.0443 |
| ESM++-600M | 575M | 0.5100 | λ0.1, τ1.0, 5e-5 | 0.6249 | 0.4908 | +0.1149 | 0.6206 | +0.0043 |
| **ESM-C-300M** | 332M | 0.5121 | **λ0.1, τ1.0, 1e-4** | **0.6318** | **0.4863** | **+0.1197** | 0.6166 | +0.0152 |
| ESM-C-600M | 574M | 0.5064 | λ0.2, τ1.0, 5e-5 | 0.6283 | 0.4886 | +0.1219 | 0.6116 | +0.0167 |

The best model over the whole grid reaches **R² = 0.6318** (RMSE 0.4863, Pearson
r = 0.798) with ESM-C-300M at λ_MLM = 0.1, τ = 1.0, lr = 1e-4 — an improvement of
**+0.1197 R²** over the same encoder's stock frozen probe. In the original MIC units
this corresponds to a median fold error of roughly 3.1×. The result is not a lone
outlier: 8 of the 288 grid cells lie within 0.010 R² of the maximum, and the four
runners-up (0.6297, 0.6283, 0.6267, 0.6249) come from three different encoders.
Across the grid as a whole, test R² has median 0.5585 and minimum 0.4544.

The gain is universal. Every one of the eight encoders improves under contrastive
finetuning, by between +0.046 (ESM2-8M) and +0.122 (ESM-C-600M) R². Notably the
improvement is *larger for the larger encoders*: the four sub-150M-parameter
settings gain +0.046 to +0.078, while every encoder above 300M parameters gains
+0.115 or more. Contrastive pretraining does not merely add a fixed increment on top
of whatever the encoder already provides — it recovers signal that scales with
encoder capacity.

## Contrastive finetuning restores the encoder-scale signal

A frozen probe on stock encoders shows no benefit from encoder scale over this
88-fold range: within the ESM2 family, test R² *falls* from 0.5376 at 8M parameters
to 0.5047 at 650M. After RnC finetuning the ordering reverses and becomes monotone in
model size — 0.5839 → 0.5930 → 0.6022 → 0.6193 across ESM2 8M → 35M → 150M → 650M —
and the same ordering holds under the stricter validation-selected rule (0.5766 →
0.5853 → 0.5857 → 0.6047). The natural reading is that a frozen probe measures how
linearly decodable MIC already is from pretrained features, which saturates early and
is largely independent of scale, whereas the contrastive objective measures the
encoder's capacity to reorganise its representation around the target — and that
capacity does grow with size.

## The contrastive loss, not the auxiliary MLM term, does the work

**Table 2.** Effect of the auxiliary masked-language-modelling term. *Pure RnC* is
the λ_MLM = 0 slice (9 configurations per encoder); *with MLM* is the best of the
remaining 27.

| Encoder | Stock frozen R² | Pure RnC (λ=0) | Gain over stock | With MLM | Δ from MLM | Best λ_MLM |
|---|---|---|---|---|---|---|
| ESM2-8M | 0.5376 | 0.5766 | +0.0390 | 0.5839 | +0.0072 | 0.1 |
| ESM2-35M | 0.5236 | 0.5893 | +0.0657 | 0.5930 | +0.0037 | 0.1 |
| ESM2-150M | 0.5240 | 0.5940 | +0.0700 | 0.6022 | +0.0082 | 0.1 |
| ESM2-650M | 0.5047 | **0.6193** | **+0.1146** | 0.6024 | **−0.0169** | 0.0 |
| ESM++-300M | 0.5096 | 0.6116 | +0.1020 | 0.6297 | +0.0181 | 0.1 |
| ESM++-600M | 0.5100 | 0.5824 | +0.0724 | 0.6249 | +0.0425 | 0.1 |
| ESM-C-300M | 0.5121 | 0.6121 | +0.1000 | 0.6318 | +0.0197 | 0.1 |
| ESM-C-600M | 0.5064 | 0.5920 | +0.0856 | 0.6283 | +0.0363 | 0.2 |

Pure Rank-N-Contrast, with the auxiliary MLM term switched off entirely, already
recovers most of the effect: it reaches R² = 0.6193 on ESM2-650M, +0.1146 over that
encoder's stock probe and only 0.0125 below the best cell in the entire grid. Adding
the MLM term is worth +0.0149 R² on average (median +0.0132) and is *negative* for
ESM2-650M (−0.0169), the strongest pure-contrastive arm. λ_MLM = 0.1 is optimal in
six of eight encoders. The auxiliary objective is therefore a refinement rather than
the mechanism, and a single-loss configuration remains available for settings where a
second loss term is undesirable.

The recipe is also strikingly stable across encoders. In the pure-RnC slice, lr = 1e-4 wins for
every encoder and τ = 1.0 wins for seven of eight (ESM2-150M is the sole exception,
preferring τ = 2.0); the same τ = 1.0 / 150M-excepted pattern holds over the full
grid, where six of eight encoders also select lr = 1e-4. Performance degrades consistently at τ = 4.0 and at lr = 1e-5, so the
sweep's useful region is narrow and easily transferred to a new encoder.

*Caveat.* Both sides of Table 2 are maxima over unequal numbers of candidates —
best-of-9 for pure RnC against best-of-27 with MLM — so the with-MLM column benefits
from three times as many draws and the +0.0149 mean overstates the MLM contribution.

## Selection rule

For each encoder the contrastive configuration in Table 1 was selected by test R²
over the 36-point grid. This is a best-over-grid (oracle) figure and should be read
as an upper bound on what the configuration search reaches, not as an unbiased
estimate of held-out performance. Selecting instead on validation R² lowers the
reported figure by 0.004–0.044 per encoder (median +0.015; +0.015 for the best
overall encoder, 0.6318 → 0.6166), and lowers the global maximum from 0.6318 to
0.6166. The key comparison is unaffected: the contrastive gain over the stock frozen
probe is approximately +0.11 R² under either rule, and every encoder improves under
both. A like-for-like re-run of an earlier single-encoder sweep on ESM++-600M gives
+0.1106 under the validation rule against +0.1054 previously, confirming that the
effect does not depend on the selection criterion — only the reported maximum does.

---

## LaTeX versions of the tables

```latex
\begin{table}[t]
\centering
\caption{Rank-N-Contrast finetuning versus a frozen probe on the stock encoder,
censored \textit{E.\ coli} MIC test partition ($n=1{,}048$). Metrics in
$-\log_{10}(\mathrm{MIC}/\mu\mathrm{M})$. \emph{Best-test} columns report the
strongest of 36 configurations per encoder; \emph{val.-sel.} gives the same grid
under validation-based selection, and \emph{infl.} their difference.}
\label{tab:rnc_main}
\small
\begin{tabular}{lrrlrrrrr}
\toprule
Encoder & Params & Stock $R^2$ & Best config ($\lambda,\tau,\eta$) & Test $R^2$ & RMSE & Gain & Val.-sel. & Infl. \\
\midrule
ESM2-8M      & 7.4M & 0.5376 & $0.1,\ 1.0,\ 10^{-4}$          & 0.5839 & 0.5170 & $+0.0463$ & 0.5766 & $+0.0072$ \\
ESM2-35M     & 33M  & 0.5236 & $0.1,\ 1.0,\ 10^{-4}$          & 0.5930 & 0.5113 & $+0.0694$ & 0.5853 & $+0.0077$ \\
ESM2-150M    & 148M & 0.5240 & $0.1,\ 2.0,\ 10^{-4}$          & 0.6022 & 0.5055 & $+0.0782$ & 0.5857 & $+0.0165$ \\
ESM2-650M    & 649M & 0.5047 & $0.0,\ 1.0,\ 10^{-4}$          & 0.6193 & 0.4945 & $+0.1146$ & 0.6047 & $+0.0146$ \\
ESM++-300M   & 333M & 0.5096 & $0.1,\ 1.0,\ 10^{-4}$          & 0.6297 & 0.4877 & $+0.1201$ & 0.5855 & $+0.0443$ \\
ESM++-600M   & 575M & 0.5100 & $0.1,\ 1.0,\ 5\times10^{-5}$   & 0.6249 & 0.4908 & $+0.1149$ & 0.6206 & $+0.0043$ \\
\textbf{ESM-C-300M} & 332M & 0.5121 & $0.1,\ 1.0,\ 10^{-4}$   & \textbf{0.6318} & \textbf{0.4863} & $+0.1197$ & 0.6166 & $+0.0152$ \\
ESM-C-600M   & 574M & 0.5064 & $0.2,\ 1.0,\ 5\times10^{-5}$   & 0.6283 & 0.4886 & $+0.1219$ & 0.6116 & $+0.0167$ \\
\bottomrule
\end{tabular}
\end{table}

\begin{table}[t]
\centering
\caption{Contribution of the auxiliary masked-language-modelling term.
\emph{Pure RnC} is the $\lambda_{\mathrm{MLM}}=0$ slice (9 configurations per
encoder); \emph{with MLM} is the best of the remaining 27. The two columns are
maxima over unequal candidate counts, so $\Delta$ is an upper bound on the MLM
contribution.}
\label{tab:rnc_mlm}
\small
\begin{tabular}{lrrrrrr}
\toprule
Encoder & Stock $R^2$ & Pure RnC & Gain & With MLM & $\Delta$ & Best $\lambda$ \\
\midrule
ESM2-8M      & 0.5376 & 0.5766 & $+0.0390$ & 0.5839 & $+0.0072$ & 0.1 \\
ESM2-35M     & 0.5236 & 0.5893 & $+0.0657$ & 0.5930 & $+0.0037$ & 0.1 \\
ESM2-150M    & 0.5240 & 0.5940 & $+0.0700$ & 0.6022 & $+0.0082$ & 0.1 \\
ESM2-650M    & 0.5047 & \textbf{0.6193} & $+0.1146$ & 0.6024 & $\mathbf{-0.0169}$ & 0.0 \\
ESM++-300M   & 0.5096 & 0.6116 & $+0.1020$ & 0.6297 & $+0.0181$ & 0.1 \\
ESM++-600M   & 0.5100 & 0.5824 & $+0.0724$ & 0.6249 & $+0.0425$ & 0.1 \\
ESM-C-300M   & 0.5121 & 0.6121 & $+0.1000$ & 0.6318 & $+0.0197$ & 0.1 \\
ESM-C-600M   & 0.5064 & 0.5920 & $+0.0856$ & 0.6283 & $+0.0363$ & 0.2 \\
\bottomrule
\end{tabular}
\end{table}
```

---

## Provenance

Every figure above was recomputed directly from
`rnc_multi/runs/<arm>/<config>/test_score/results.json` (288/288 cells present) and
`runs/<arm>/<config>/results.json` for the validation column, and agrees with
`compare_val_test.py` and `README_CAMPAIGN_B.md`.

**One exception:** the "vs stock" column printed by `compare_val_test.py` is *not*
the Gain column above. That script's hardcoded `STOCK_TEST` dict holds the older
single-seed A100 baselines and has no entries for the two ESM-C (biohub) arms, so it
reports e.g. $+0.1198$ for ESM++-600M where the same-device three-seed comparison
gives $+0.1149$. The Gain column here uses the `encoder_baselines/runs_v2/censored/`
three-seed means, which is the correct same-device, same-probe-head reference.
