# Internal CoT via Looped Layers

## Experiments, negative results, and failure localization

> **AI-generated document.** This repository was written by an AI research agent (DeepSeek Harness, `deepseek-v4.1-flash`) under human direction. The experiments it describes were designed and run by the AI. No human hand-wrote this text. See [AI_DISCLOSURE.md](AI_DISCLOSURE.md) for who did what and how far to trust it.
>
> **Documentation only.** By request, this release contains only Markdown documents (plus licence/citation metadata). No Python scripts, model checkpoints, raw datasets, or raw logs are included.

---

## What this is

A record of a single-GPU (RTX 5080, 16 GB) investigation into **internal chain-of-thought (CoT)** — replacing an explicit chain written in the context window with computation inside a looped transformer. The project ran in three stages:

1. **Synthetic from-scratch scratchpad loops** — a weight-tied `pre → loop → post` model that commits one token per round and uses an exact KV cache. On controlled serial reasoning tasks it matches an external-CoT teacher at the same parameter count, was causally faithful in the committed-token intervention study, and is cheaper per hop.
2. **Real-data depth allocation** — what happens when the chain and/or answer readout are made shallow on real CoT data (MAWPS, GSM8K-short, HotpotQA-2gold). The cheap internal-CoT recipe collapses; a 2×2 depth-allocation experiment locates the bottleneck to the chain on MAWPS and to the answer readout on HotpotQA.
3. **Real-LLM middle-layer looping and entry-skip** — on pretrained Qwen2.5-0.5B-Instruct and Qwen3-0.6B, a true `pre | loop ×k | post` architecture was tested with the prompt processed once through all layers and only chain tokens entering the middle loop. **Middle-layer looping failed**; a distilled entry adapter that substitutes for skipped early layers produced a **bounded positive result on GSM8K-short** (point-estimate near-full, ≈11% fewer analytic FLOPs), but not near-full on MAWPS, and skip-middle worked only in the opposite task pattern. Final ablations localized the failure to **fluent-but-wrong arithmetic at chain result tokens**, not to output readout, formatting, or text degeneration.

The full record — conception, methods, conclusions, and the specific numbers — is in **[REPORT.md](REPORT.md)**. Related work is in **[PRIOR_ART.md](PRIOR_ART.md)**.

**Pre-CoT architecture archive (companion repository):** the earlier half of the project — an 88-chapter technical log of neural-architecture and bio-inspired learning experiments, plus CT-Loop, fast-weight memory and Loop-LM — is archived as documentation and figures only at **[qingyiqiuci/neural-architecture-experiments](https://github.com/qingyiqiuci/neural-architecture-experiments)**. It is also AI-written and unreviewed, and retains its own retractions; read it if you want the full history that led to this CoT stage.

---

## Headline findings

### 1. Synthetic: cached scratchpad loop matches external CoT, faithfully and more cheaply

- On synthetic serial tasks (TextHops K=6/8, BPEHops, CycleChain K=32/64/128; earlier scratchpad variants also solved WordArith and Pointer), a 10.29M cached-scratchpad model matches a 3-layer external-CoT teacher of the same parameter budget at **accuracy 1.0** with `round_acc=[1]×K` (held-out 4,096-sample accuracy ≈0.999).
- Causal interventions (run on the v2 scratchpad checkpoints, not re-run on v3): **29,632 / 29,632** in-domain interventions are graph-consistent; committing a wrong token makes the answer follow the wrong chain.
- At K=8 (10.29M): analytic FLOPs **0.983 G** for the cached scratchpad vs 1.031 G for a KV-cached teacher and 7.662 G uncached; eager latency at bs64 **9.87 ms** vs 13.02 ms (teacher + KV) and 25.18 ms (uncached). Training forward FLOPs 0.953× teacher. On CycleChain K=32, end-to-end (teacher early-stopped at 1200 steps + 1000 fine-tune steps) reaches **0.949× teacher FLOPs / 0.989× wall clock** at bs64 (fresh 1024 accuracy 0.9951).
- A 24-layer mixed model (prompt through all 24 layers; chain tokens only the last 2) reaches **1.0** and saves 11.5% FLOPs (L12: −10.4%; L24: −11.5%); the mixed-depth saving grows with model depth. Separately, in the cached-v3 three-block design, long-chain inference (CycleChain S=19, K=32/64/128) saves **20.7/25.7/29.1%** FLOPs vs a KV-cached teacher (bs64 wall −12/19/26%). A mixed L24/K=32 analytic path is −56.99% but that run was not completed. Wall-clock gains are not uniform: GPT-2 mixed2 short-chain training ≈1.0×; K=32 inference at bs32 is +1.7% slower; short-chain cached-v3 inference is faster than teacher-KV (eager 9.87 vs 13.02 ms at K=8).

### 2. Real data: cheap shallow internal CoT fails, and where the depth goes is task-dependent

- Qwen2.5-0.5B-Instruct / MAWPS (n=520): plain SFT **65.77%**, external-CoT SFT (full 24 layers) **84.04%** (+18.27 pp), mixed-depth internal CoT with chain tokens only through the last 2 layers **1.15%**. A depth scan (ncl=4/6/8/12/16/20 → 2.88/9.62/9.42/51.15/54.23/68.65%) shows no partial-depth sweet spot; 1500-step training does not rescue it.
- HotpotQA-2gold (long-sentence chain, and a 3.75×-shorter compact entity chain) collapses similarly; shallow layers can copy a title-only chain with 95–98% exactness yet answer only 30–41% vs 52.4% full.
- **2×2 depth allocation** (chain shallow/full × answer shallow/full):
  - **MAWPS**: chain-full + answer-20-layers = **82.50%** vs full 84.04% (−1.54 pp, n.s.; saves only 0.9% eval / 5.5% train FLOPs); chain-shallow + answer-full stays at **61.7–69.4%** (≈plain). Depth is spent in *writing the chain*; “shallow chain + full-depth readout” is not a cheap win. At ncl=2 the 69.04% comes from the full-depth answer position re-deriving from the question: first-step arithmetic is correct in only 1.9% of rows, yet wrong-first-step rows still finish 69.0% correct. At ncl=16/20 first-step correctness is much higher (~50%/46%), but the chain still writes wrong often enough that the arm stays ≤69.4%.
  - **HotpotQA-2gold format B**: the pattern reverses — chain-shallow + answer-full recovers only **47.2–48.6%** (≈plain 52.2%), while chain-full + answer-shallow stays at **4.0/25.0/36.8%** (ncl=2/8/16) even though the chain is 100% exact at ansSH16. Depth there is spent in the *answer readout*.
  - Either way: making the non-bottleneck side *meaningfully* shallow falls to plain or worse; the sole near-full exception (MAWPS answer-20-layers, 82.50%) saves only 0.9% eval / 5.5% train FLOPs, so there is **no near-full and clearly cheap sweet spot**.

### 3. Real-LLM middle loop: negative; entry-skip: bounded positive on GSM8K-short only

- Middle-layer loop (`pre=0..a−1`, `loop=[a..b]` repeated k×, `post=b+1..23`; prompt full pass once, prompt KV fixed; only chain tokens enter the loop; LoRA r=32, 500 steps):
  - MAWPS, 3 seeds: full S24 **82.12±1.57%**; best C≤20 loop (a=6,b=7,k=2) **62.76±0.95%** vs same-C straight S20 **61.47±2.11%** (sign flips across seeds); C24 loop (a=8,b=15,k=2) **61.22±2.62%** vs full 82.12 (−20.90 pp). **No reliable gain at equal or lower C, and the loop is far below full.**
  - Mechanism probe: with chain tokens first passing real layers 0..7, loop (8..11)×2 reaches **81.47±3.57%** ≈ full 82.12 — but at C=28 > full C=24, so it is not cheaper. The loop works only once the chain is already in-distribution; it does not replace the missing early layers.
- **Entry-skip** (chain enters at layer `a`; a distilled 4d→1024→d context MLP adds the predicted layer-`a` hidden state to raw chain embeddings, then layers `a..L−1` run once; no loop):
  - **GSM8K-short, point-estimate near-full:** Qwen2.5-0.5B S16+entry **58.50±4.62%** (5 seeds) vs full **59.94±1.36%** (3 seeds, s0–2) (−1.44 pp vs the 3-seed full mean; paired common s0–2 difference +1.26 pp, 2/3 positive); vs S16 straight **36.31±1.90** (+22.19 pp). Qwen3-0.6B S19+entry **71.83±1.88%** vs full **72.02±2.04%** (both 5 seeds, −0.19 pp; 2/5 seeds positive; paired t 95% CI [−4.26,+3.88]); vs S19 straight **55.87±1.33** (+15.96 pp). See REPORT §5.6 for the four entry protocols and why none is a 5-vs-5 equivalence test.
  - Corrected analytic FLOPs: **0.887× full** (saves **11.2–11.3%**) in both model families; plain is cheaper (0.555–0.561× full; entry ≈1.59–1.60× plain). Savings come only from chain tokens; the prompt prefill remains full depth.
  - **Not equivalence, not better than full, not independent prospective:** same 213 GSM8K-short test items across rounds; entry recipe selected on the 0.5B same items; LoRA only; no full fine-tuning or second dataset.
  - **MAWPS entry does not reach near-full:** val-clean 5-seed **69.88±3.27%** vs full 80.77±3.01 (−10.89 pp). On MAWPS, *skip-middle* straight (real layers 0..7/0..9, skip 8..10/10..11, straight to 23; C=21/22) is near-full: **78.77±2.34 / 79.58±2.58** — but both skip-middle windows **fail on GSM8K-short** (54.62±3.13 / 53.87±3.70). The repair is task-dependent; no universal scheme.
- **FLOPs erratum:** an earlier formula omitted a ×T attention factor (affecting both families) and under-counted q/o projections on Qwen3 (where `q_dim=2d`; Qwen2.5 has `q_dim=d`). Corrected values are used everywhere above; old Qwen2.5 ratios were **high** by ~0.5–1 pp (old savings were low by ~1 pp): GSM C16+entry 0.897→0.887; MAWPS C16+entry ~0.95→0.941/0.931; plain 0.561→0.555/0.559. Accuracy and statistical conclusions were unchanged.

### 4. Failure localization: fluent but wrong arithmetic at chain result tokens; not an output-readout problem

- Round-8 ablations reproduced five archived seed-0 arms exactly: full 80.77%, loop 64.62%, entry 71.35% (archive-split), GSM full 59.15%, GSM skip 58.22%.
- **Phenomenon:** MAWPS loop wrong rows (184/520): 100% have a `####` answer and all lines are parseable `expr = rhs`; 0% duplicate lines; 98.9% contain a literal arithmetic error; 97.8% of first errors are in the first equation; 100% of answers equal the last (wrong) computed value. Typical: `12 - 5 = 7 / 7 * 7 = 17 / #### 17` against gold 49. Entry wrong rows show the same pattern (97.3% arithmetic error, 100% answer follows chain). The CoT is well-formed and fluent; the **arithmetic content** is wrong. Full-baseline errors are the same mode, just fewer.
- **Full-depth control:** retraining the loop arm at full depth (same data/LoRA/steps/seed) restores **64.62 → 80.77% (+16.15 pp)**. Entry → full baseline is +9.42 pp. Adding the same ctxmlp entry at layer 0 of a full-depth chain yields only 68.27% — the entry is position-specific, not a generic booster (not a clean depth-only control).
- **Output-only calibration fails:** freezing the backbone and training a residual linear (803,712 params) or MLP (918,912 params) on the final normed hidden before `lm_head` (gold-prefix states, 90/10 train/val early stop) did **not** improve greedy accuracy: loop 64.62→56.92 (linear) / 63.08 (MLP); entry 71.35→68.46 / 71.15. Val NLL dropped sharply while test NLL rose — overfitting. Under a gold chain, the answer region’s top-1 accuracy is already **0.9997/0.9991/1.0000** (full/loop/entry); the readout is not the bottleneck.
- **Entropy / top-1 trajectories:** MAWPS TF (gold prefix) mean entropy 0.0482 (full) → 0.2056 (loop) / 0.0735 (entry); top-1 accuracy 0.9590 → 0.8810 / 0.9387; NLL 0.2083 → 0.5077 / 0.2943; answer-token accuracy stays 1.0. Free-running wrong rows remain confident: mean top-1 probability 0.950 (loop) and 0.955 (entry) vs 0.971 (full wrong); ~88% of their tokens have top-1p ≥ 0.9. Entropy rises, but **confidently wrong**; entropy alone is not a reliable alarm.
- **Role-aligned onset (MAWPS, gold-prefix TF):** answer-region top-1 accuracy is ~0.999–1.000 in all arms. The degradation is at **result digits**:
  - entry: operand 0.9665 (≈full 0.9668), operator 0.9904 (≈0.9942); **first result digit 0.7669 vs 0.8388**, later result digits 0.7570 vs 0.8492; gold-prefix first-error role shifts from operand 90→89 but **result_first_digit 103→130**.
  - loop: operand 0.9458, operator 0.9712, **first result digit 0.7482**, **later result digits 0.5098** (entropy 0.215→0.932), later-result first errors 43→72 and operator first errors 3→8.
  - Free-running wrong-row first mismatch: entry 98/149 at the first result digit (operand 27, later result 17); loop 91/184 at first result digit, 48/184 at operand, 34/184 at later result digits; neither has a single answer-region-first failure. → **entry-skip breaks at computing the first result; loop also degrades operands and later result digits; both then propagate errors autoregressively and the answer faithfully follows the wrong chain.**
- **GSM8K-short skip (seed 0):** full 59.15% vs skip cp8→a11 **58.22%** (−0.94 pp; 3-seed archive gap 5.32 pp from s1/s2). TF entropy 0.2175→0.2505; free-run 0.2224→0.2491; no clear result-token-localized pattern. The GSM skip failure is weaker and seed-sensitive; we do not over-read it.

> **Path note.** The Stage-2 depth-allocation numbers (MAWPS full 84.04%, ansSH20 82.50%, chainSH 61.7–69.4%, HotpotQA-B 52.20/52.40, etc.) come from the earlier HF evaluation path and are single-seed (or archived single-seed references); the Stage-3 real-LLM numbers use the new path whose full baseline is **82.12±1.57 (3 seeds) / 80.77±3.01 (5 seeds)**. Do not compare accuracy across the two paths; Stage-3 uses 82.12 when comparing to earlier 3-seed loop/entry arms and 80.77 for the 5-seed set.

---

## Claim boundary (short form)

**Supported within scope:** synthetic from-scratch looped scratchpads can match external CoT on short, closed-vocabulary serial tasks (accuracy, faithfulness, and per-hop cost); on real CoT data with a 0.5B/0.6B model, LoRA and 500 steps, cheap shallow internal CoT fails and the depth bottleneck is task-dependent (MAWPS: chain; HotpotQA: answer readout); on real-LLM CoT, middle-layer looping is not a cheap win; entry-skip can reach point-estimate near-full on GSM8K-short across two model families at ≈11% analytic FLOPs savings, but not on MAWPS; the observed failures are fluent-but-wrong arithmetic at result tokens, not output formatting/readout.

**Not supported / not claimed:** that looping or latent reasoning is impossible or useless in general; that “no one has thought of this” (see [PRIOR_ART.md](PRIOR_ART.md)); that full fine-tuning, larger models, other loop designs or other tasks would fail; statistical equivalence or superiority of entry-skip over full; wall-clock savings (only analytic FLOPs were computed; the greedy decoder recomputes the prompt without a token cache); that the round-8 ablations are multi-seed (they are seed-0); that entry-skip or skip-middle is universal across tasks.

---

## Repository contents

| File | What it contains |
|---|---|
| **[REPORT.md](REPORT.md)** | Full research record: idea/conception, methods, conclusions, and detailed results/tables (synthetic → depth allocation → real-LLM loop/entry/skip → failure localization). |
| **[PRIOR_ART.md](PRIOR_ART.md)** | Closest public work (verified links/dates) and how this record relates to it. |
| **[AI_DISCLOSURE.md](AI_DISCLOSURE.md)** | Who (AI vs human) did what, what is excluded, reliability caveats. |
| [CITATION.cff](CITATION.cff) | Citation metadata. |
| [LICENSE](LICENSE) | CC BY 4.0 for these documents. |

**Suggested citation:** qingyiqiuci (2026). *Internal CoT via Looped Layers: Experiments, Negative Results, and Failure Localization.* GitHub: <https://github.com/qingyiqiuci/internal-cot-loops>. AI-generated research record; not peer-reviewed.

**Companion (pre-CoT) archive:** qingyiqiuci (2026). *Neural Architecture Experiments on One RTX 5080: An AI-Written, Retraction-Aware Research Log (2026).* GitHub: <https://github.com/qingyiqiuci/neural-architecture-experiments>.

---

## Bottom line

- **Looped internal CoT works on the synthetic tasks it was designed for** — when the chain is short, closed-vocabulary and trained from scratch.
- **Making real CoT shallow is not a cheap win:** the chain (MAWPS) or the answer readout (HotpotQA) needs near-full depth; the middle-layer-loop attempt on a pretrained LLM failed, and full-depth controls plus role-aligned diagnostics locate the failure in chain arithmetic, not in formatting or answer readout.
- **The one bounded positive on real data is entry-skip on GSM8K-short:** point-estimate near-full across Qwen2.5-0.5B and Qwen3-0.6B, saving 11.2–11.3% analytic FLOPs — at the cost of lower accuracy than full, no statistical equivalence, reused test items, LoRA-only training, and no wall-clock demonstration.
- **This is not a “don’t try” sign.** It is a map of what failed under one small-model/small-compute regime, and of where a future attempt should look (see final sections of the report and prior-art notes).
