# Terminal-Bench — the quality axis of the frontier

**Purpose:** one comparable coding-agent score per study model, so the
frontier can rank configurations on what they deliver and not only on what
they cost. Consumed by `CONFIG.QUALITY` in the explorer (chart H's x-axis
and the frontier table's score columns).

Three versions are carried, **2.1**, **4.0** and **4.1**, because Artificial
Analysis publishes all three and 2.1 does not rank this field the way the
4.x versions do (§ 4). Chart H's axis toggles between them; the table prints
the axis's column and, on request, the other two.

## 1. Why one lab, one harness

Vendor model cards report Terminal-Bench on whichever version and agent
harness flattered the launch (DeepSeek's card gives V4-Flash-0731 82.7 on
"2.1"; Z.ai's GLM-5.2 launch post 81.0). Different harnesses, different
scaffolds, different effort settings: not comparable across vendors. The
study therefore takes every score from **one independent lab under one
protocol per version** — Artificial Analysis — and ignores the vendor
figures. The cost of that choice is a lower absolute level (AA's numbers run
3–9 points under the cards on 2.1); the frontier only needs the ordering and
the gaps.

**One exception, by owner decision (2026-09-10):** DeepSeek-V4.1-Flash was
released that day with **no AA run of any Terminal-Bench version** (there is
no `artificialanalysis.ai/models/deepseek-v4-1-flash` page — checked
2026-09-10, HTTP 404 — and no DeepSeek V4.1 entry in the model list embedded
in AA's other pages), and the owner chose to carry the vendor card's own
**90.6 (2.1)** and **31.2 (4.0)** rather than leave the row unscored. Both
are DeepSeek Harness, Minimal mode, `reasoning_effort=100`, 1M-token
context, N=3 samples per task, no network on 2.1. It is the only row not
measured under AA's protocol, and the card itself shows why the one-harness
rule exists: the same model at the same effort scores 84.1 (Codex scaffold)
to 90.6 (DSH Minimal) on 2.1, a 6.5-point spread from the scaffold alone
(`research/model_dsv41flash.md` § 5); the card publishes no per-scaffold
split for 4.0, so that version's caveat is the same in kind and unknown in
size.
Going by the other seven models, AA's numbers will likely land lower (an
expectation, not a measurement) — and the same card's 2.1 figures for the
two models AA has also run sit 4.3 and 4.0 points above AA's (GLM-5.3 88.2
vs 83.9; V4-Flash-0731 82.7 vs 78.7). On 4.0 the gap runs the *other* way for both models AA has
also run — AA 12.1% vs the card's 7.0 for V4-Flash-0731, AA 41.9% vs the
card's 37.9 for GLM-5.3 — so on 4.0 not even the sign of the vendor bias is
settled, and "expect the AA number to be lower" does not transfer. The vendor figures are to be **replaced by the AA numbers the day
they publish**, and the ledger rows and `CONFIG.QUALITY.DSV41F.source` carry
the provenance until then.

**Replaced on 4.0, 2026-11-04.** AA now lists DeepSeek V4.1 Flash (Max),
release date 2026-09-10, the study's checkpoint: **26.8% on 4.0 (53/198)**,
which replaces the card's 31.2. AA has no 2.1 run of it and has stopped
running its legacy 2.1 eval on new models, so the card's 90.6 stays on 2.1.
It is the one vendor figure left on the frontier, and
`CONFIG.QUALITY.DSV41F.source.tb21` names it. (AA also lists a later
checkpoint, DeepSeek V4.1 Flash 1017, at 33.8%; the study's row is the
09-10 one.)

**Protocols (AA methodology page, read 2026-09-10; 4.1 read 2026-12-04):**

| | Terminal-Bench 2.1 | Terminal-Bench 4.0 | Terminal-Bench 4.1 |
|---|---|---|---|
| status at AA | legacy eval | Intelligence Index v4.3 to v5.0.1 | Intelligence Index since v5.0.2 (2026-12) |
| tasks | 89 | 66 | 4.0's 66, same instructions and environments |
| harness | Terminus 2 (E2B sandbox) | mini-SWE-agent v2.4.6 (per-task verifier container) | mini-SWE-agent (per-task verifier container) |
| repeats | 3 | 3 | 3 |
| scoring | pass@1 averaged over repeats | pass@1 averaged over repeats; a task passes only if every test passes, verifier timeout counts as failure | as 4.0, with updated verifiers ("reliability and resistance to reward hacking") |
| denominator | 267 runs | 198 runs | 198 runs |

Every fraction below is an exact multiple of 1/267 or 1/198, which is how the
numbers were checked against the pages.

**4.0 and 4.1 are one set of runs, graded twice.** For a model AA had run on
4.0, it "score[s] the saved output of those runs with the 4.1 verifiers and
do[es] not run the tasks again". The 4.1 column is therefore not a second
sample: where it differs from 4.0 (by at most three runs of 198 on this
study's models), a verifier changed its verdict on the same trajectory. A
model released after the switch, such as Qwen4-35B-A3B, has a 4.1 run
only.

**Variant rule:** the *reasoning* variant at the effort AA ran for its
Intelligence Index (the agentic-coding workload the study models runs the
model thinking). Where AA lists several effort levels, the one carrying
the index score was taken. The explorer's FP16-KV and NVFP4 arms inherit
their base model's score — quantisation loss on this benchmark is not
measured, and a per-arm guess would rank the frontier on the guess.

## 2. Ledger

Read from the per-model pages' embedded dataset (`terminalbenchV21` and
`terminalbenchV40` fields), 2026-09-10; re-read 2026-11-04, when
Mistral-Large-4 joined, from the same dataset, whose fields are now named
`terminalBench21` and `terminalBench40`. Every AA figure read on 2026-09-10 was
unchanged. Kimi-K3.1-Pro's row was read 2026-11-05, when it joined; the
other rows were not re-read that day. **2026-12-04:** every row re-read from
its own page, adding the `terminalBench41` field; every 2.1 and 4.0 figure
was unchanged. Percent = runs passed / 267 (2.1) or / 198 (4.0, 4.1).

| Explorer key | AA slug | AA name | TB 2.1 | runs | TB 4.0 | runs | TB 4.1 | runs | AA release date |
|---|---|---|---|---|---|---|---|---|---|
| `27B` | `qwen3-8-27b` | Qwen3.8 27B (xhigh) | **79.8%** | 213 | **5.6%** | 11 | **5.6%** | 11 | 2026-08-14 |
| — | `qwen3-6-27b` | Qwen3.6 27B (Reasoning) — the model `27B` was until 2026-09-05 | 60.7% | 162 | — | — | — | — | 2026-04-22 |
| — | `qwen3-6-35b-a3b` | Qwen3.6 35B A3B (Reasoning) — the model `35BA3B` was until 2026-12-05, when Qwen4-35B-A3B replaced it; figures unchanged | **44.9%** | 120 | **0.0%** | 0 | **0.0%** | 0 | 2026-04-16 |
| `MM35` | `mistral-medium-3-5` | Mistral Medium 3.5 (high) | **50.6%** | 135 | **0.0%** | 0 | **0.0%** | 0 | 2026-04-29 |
| `GLM52` | `glm-5-3` | GLM-5.3 (max) | **83.9%** | 224 | **41.9%** | 83 | **40.9%** | 81 | 2026-08-18 |
| — | `glm-5-2` | GLM-5.2 (max) — the model `GLM52` was until 2026-09-06 | 77.9% | 208 | — | — | — | — | 2026-06-16 |
| `DSV4F` | `deepseek-v4-flash` | DeepSeek V4 Flash 0731 (Reasoning, Max Effort) — out of the study 2026-09-10 → 09-16, figures unchanged | **78.7%** | 210 | **12.1%** | 24 | **12.1%** | 24 | 2026-07-31 |
| `DSV4FV` | `deepseek-v4-flash-vision` | DeepSeek V4 Flash Vision (Max) — **read 2026-10-02**, when the model joined the study. Its card's own 2.1 figure is 83.9 (DeepSeek Harness), above 0731's 82.7; AA has it *below* 0731 | **74.2%** | 198 | **12.1%** | 24 | **11.1%** | 22 | 2026-08-21 |
| `DSV41F` | `deepseek-v4-1-flash` | DeepSeek V4.1 Flash (Max). **2.1 is the vendor card's figure** (§ 1 exception): pass@1 on the **DeepSeek Harness, Minimal mode, max reasoning effort, 1M context**, from `https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash` (README, read 2026-09-10); AA has no 2.1 run. **4.0 is AA's run, read 2026-11-04**, replacing the card's 31.2 | **90.6%** (vendor) | — | **26.8%** | 53 | **28.3%** | 56 | 2026-09-10 |
| `Q38FN` | `qwen3-8-flash-next` | Qwen3.8-Flash-Next | **86.1%** | 230 | **25.3%** | 50 | **24.2%** | 48 | 2026-08-26 |
| `GLM53F` | `glm-5-3-flash` | GLM-5.3-Flash (max) | **84.3%** | 225 | **32.8%** | 65 | **32.8%** | 65 | 2026-08-26 |
| `ML4` | `mistral-large-4` | Mistral Large 4 (High) — **read 2026-11-04**, when the model joined the study. AA has no 2.1 run. Mistral's technical report claims 41.0% on 4.0, labelled "AA Coding Agent Index", a different AA index run inside coding agents: it is Large 4 in Mistral Vibe at high effort, 41.4% (82/198), the largest agent-over-mini-swe-agent gain AA shows for any model (+16.7; most models sit within ±4). This column is AA's mini-swe-agent run (`model_mistral_large4.md` § 9) | — | — | **24.7%** | 49 | **24.7%** | 49 | 2026-10-29 |
| `K31P` | `kimi-k3-1-pro` | Kimi K3.1 Pro (AA labels no effort; the card's default is max) — **read 2026-11-05**, when the model joined the study. AA has no 2.1 run. Moonshot's card reports 65.7% on 4.0, run in Claude Code; AA's mini-swe-agent run lands 1.5 points above it, so the score holds across two harnesses, unlike Mistral-Large-4's (`model_kimi_k31pro.md` § 9) | — | — | **67.2%** | 133 | **68.2%** | 135 | 2026-10-23 |
| `Q4A3B` | `qwen4-35b-a3b` | Qwen4 35B A3B (xhigh) — **read 2026-12-04**, when the model joined the study. AA has no 2.1 and no 4.0 run: released after AA's switch to 4.1, it was run on **4.1** only, 21.2% (42/198), the figure Qwen's card cites. It is the model that made 4.1 the default axis (§ 4) | — | — | — | — | **21.2%** | 42 | 2026-12-04 |

A `—` in a 4.0 or 4.1 column is **no run**; a **0.0%** is a *measured* zero (0 of
198 runs passed) and is plotted. The two are different facts and the
explorer keeps them apart: `frontierScore` tests `Number.isFinite`, not
truthiness, so a measured zero is a dot at the left edge and a missing run
is an absence.

Not taken, for the record: Qwen3.8 27B's other effort levels (2.1 low 67.4%,
medium 65.2%, non-reasoning 49.1%; 4.0 low 2.5%, medium 5.1%, non-reasoning
no run — xhigh is the level AA's index runs), the non-reasoning variants
(Qwen3.6 27B 51.3%, GLM-5.2 51.7% on 2.1, none of which has a
4.0 run) and AA's *Terminal-Bench Hard* (only four of the seven models in the
study on 2026-09-10 have a run, so it cannot be an axis).

Source pages: `https://artificialanalysis.ai/models/<AA slug>`; protocols
`https://artificialanalysis.ai/methodology/intelligence-benchmarking`;
leaderboard `https://artificialanalysis.ai/evaluations/terminalbench-v4-0`.
AA's data API (`/api/v2/data/llms/models`) serves the same fields behind a
free key; the pages were used because no key was on hand.

## 3. What the score does and does not say

- It is a **model** property. Every row of a model — TP2, DP4, FP16-KV —
  gets the same x; the vertical spread at one x is what the topology costs.
- It is **not** the study's workload. AA's runs are at the vendor's max
  effort; the explorer's tokens-per-request come from an agentic trace
  not published in this repo. A cheaper effort setting would
  score lower and generate fewer tokens; neither side of that trade is in
  the model yet.
- It moves. Seven AA-scored models released between April and August 2026
  span 51 to 86 points on 2.1 and 0 to 42 on 4.0; the two newest lead 2.1 but
  on 4.0 they trail GLM-5.3, released eight days earlier. The benchmark itself
  moves too: AA regraded every 4.0 run under 4.1's verifiers in December 2026,
  which moved five of this study's models by two or three runs of 198. Re-read the
  ledger when a model is added, and record the date.
  The default for a model without a run on a version is `null` (left off that
  axis, `—` in that column): Mistral-Large-4 and Kimi-K3.1-Pro on 2.1,
  Qwen4-35B-A3B on 2.1 and 4.0. The one departure is
  DeepSeek V4.1 Flash's vendor 2.1 figure (§ 1): read its 2.1 lead over
  Qwen3.8-Flash-Next (86.1, AA) as *unknown*, not as 4.5 points.

## 4. Why several versions, and not one

2.1 and the 4.x versions rank the top of this field differently, and the
difference is not noise:

| | 2.1 | 4.0 | 4.1 |
|---|---|---|---|
| spread over the study models with a run (eight on 2.1, ten on 4.0, eleven on 4.1) | 40.0 pts (50.6–90.6) | 67.2 pts (0.0–67.2) | 68.2 pts (0.0–68.2) |
| spread over the **top four** | 6.7 pts (83.9–90.6) | 40.4 pts (26.8–67.2) | 39.9 pts (28.3–68.2) |
| best AA-measured model | Qwen3.8-Flash-Next 86.1 | Kimi-K3.1-Pro 67.2 | Kimi-K3.1-Pro 68.2 |
| GLM-5.3 vs Qwen3.8-Flash-Next | −2.2 | **+16.7** | **+16.7** |
| models scoring 0 | none | one | one |

On 2.1 the four strongest models are inside 7 points, which is roughly the
spread one scaffold change produces on the same model (§ 1) — the version
has saturated for this field. On 4.0 the same four are inside 17, and
Kimi-K3.1-Pro, which AA ran on 4.0 only, leads them by 25 points. How many
steps chart H's staircase then has depends on the explorer state, not on the
benchmark alone: the efficient set is recomputed per GPU, load and price, so
at the 64-user H200 default the 2.1 staircase has two steps
(Qwen3.8-Flash-Next and DeepSeek-V4.1-Flash, both TP8) and the 4.0 staircase
three (GLM-5.3-Flash joins), while at 8 users on 8×H200 the 2.1 staircase has
two steps and the 4.0 staircase four (GLM-5.3 joins) — the same rows,
reordered by the axis (counted 2026-11-04).
Reading 4.0 as "the harder, therefore better" axis is tempting and wrong in
one direction: it is also a *different harness* (mini-SWE-agent, not
Terminus 2) and a *smaller* task set (66, not 89), so a 0.0% is 0 of 198
runs and carries a wide binomial interval at the bottom of the scale. What
the explorer claims is only that the choice of version changes which
configurations are Pareto-efficient, so the reader should see each — hence
the toggle rather than a pick.

4.1 adds no new ranking to that picture: it regrades 4.0's runs (§ 1), moves
no model by more than three runs, swaps only Mistral-Large-4 and
Qwen3.8-Flash-Next (24.7 against 24.2), and splits the tie between
V4-Flash-0731 and its Vision sibling (12.1 against 11.1). It is carried because it is the
version AA now runs, and so the only one a new model gets.

The default axis is **4.1** since 2026-12-04, by the rule the owner set on
2026-11-04: the version every study model has an AA run on. That rule moved
the default from 2.1 to 4.0 when Mistral-Large-4 joined with a 4.0 run only,
AA having stopped running its legacy 2.1 eval on new models; it moved it
again when Qwen4-35B-A3B joined with a 4.1 run only. It is a presentation
default, not a judgement that 4.1 is the better benchmark.
