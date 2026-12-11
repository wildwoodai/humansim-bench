# HumanSim-Bench v1.3

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)](./pyproject.toml)
[![Hugging Face Dataset](https://img.shields.io/badge/Hugging%20Face%20Dataset-wildwoodai%2Fhumansim--bench-yellow)](https://huggingface.co/datasets/wildwoodai/humansim-bench)
[![Hugging Face Model](https://img.shields.io/badge/Hugging%20Face%20Model-wildwoodai%2Fcustomer--simulator--vlm-orange)](https://huggingface.co/wildwoodai/customer-simulator-vlm)
[![Companion Model & Plugin](https://img.shields.io/badge/Plugin%20%26%20Model-CustomerVLM--v4.5--GRPO%20%2B%20Kids--v3.1-green)](https://github.com/wildwoodai/customer-simulator-vlm)

**An open-source, zero-circular-judge benchmark for testing whether an AI model truly behaves like a real human app user — spanning Adult Web/Mobile (`--track adult`, 44 pixel screens), Child / Age-7 iPad Learning Apps (`--track kids`, 17 pixel screens), and External Real-Human Anchors (`--track external`: `SimBench` population distributions + Kahneman-Tversky Prospect Theory framing + `RealUserSim` external human PPL) in one unified package.**

![CustomerVLM-v4.5-GRPO & Kids-v3.1 SWA vs. Open-Weights VLMs](./docs/charts/chart_01_overview_vs_competitors.png)

---

## Plain-English Guide: Why This Benchmark Exists

### 1. Why Is Measuring "Humanness" So Hard?

It is easy to make an AI *sound* casually chatty for one sentence. It is much harder to make an AI actually **behave like a real non-technical person** trying to use a website:

- **Real people skim, miss corner links, and hit walls.** Large adult-literacy studies (OECD PIAAC) show everyday non-technical adults focus down the middle of the page, get stopped by tech jargon (*"RFC-1123 Workspace Slug"*, *"RBAC JSON"*), and miss tiny gray buttons tucked in a side margin.
- **Real people blame themselves first, then leave.** When a Save button silently does nothing or a Submit button stays grayed out without explaining why, real users doubt themselves (*"Did I miss a box?"*) and abandon frustrating flows ~70% of the time — or work around the site by calling or texting instead.
- **Real people aren't clones.** A rushed 27-year-old on a phone break and a careful 59-year-old on a home laptop react differently to the exact same screen.

### 2. Why Normal AI Benchmarks Fail Here

Most synthetic-user evaluations make two fatal mistakes:

1. **AI Grading Its Own Homework:** Research (*Panickssery et al., NeurIPS 2024*) proved that LLM judges systematically recognize and favor their own writing style. Asking an AI *"Rate how human this sounds 1–10"* creates a rigged echo chamber.
2. **Text-Only Checks Hide Visual Blindness:** A fine-tuned model can ace text-only psychology or chat benchmarks while quietly losing the ability to notice a grayed-out button or a mobile cookie banner covering a Submit button! (Our benchmark literally caught that exact regression on our own `CustomerVLM-v1` model — and guided us straight to fixing it in `CustomerVLM-v2`!)

### 3. How `HumanSim-Bench` Tests Simulators Honestly (4 Layers + Distributional Math)

Every score in `HumanSim-Bench` is **objective, deterministic, statistical, or human-anchored** — zero circular LLM judges:

| Layer | What It Tests (Plain English) | Key Metrics & Research Basis |
| :--- | :--- | :--- |
| **Distributional NLL** | Does the model assign realistic probability to *real unseen human choices and everyday UX reactions*, instead of only loving its own robotic prose? | Token-level NLL & Perplexity on unseen OOD everyday UX reactions + optional `Psych-101`/`WildChat` splits; **Human-vs-Generated PPL Ratio** (*Centaur*, *Nature* 2025) |
| **Layer 1 · Visual Funnels** | On 6 multi-step visual web flows (surprise annual charge, jargon onboarding, buried unpaid filter, retention cancel maze, silent save freeze, clean booking), does it abandon & back out like real humans instead of stubbornly forcing every task — and do its *journeys* match humans, not just its outcomes? | High-friction vs. clean abandonment rate, Macro-Action JS distance, Clickstream Levenshtein similarity, Markov transition JS, Time-Weighted LCS, **Human-Normalized Gap (`HNG`)**, **Transition Top-10 Jaccard**, **Step-Count $W_1$**, **Session Discriminator ROC-AUC**, plus `--telemetry-file` (*ShopCART*, *SimGym*, *OmniBehavior*, *COGENT*, *Movin et al.*) |
| **Layer 2 · UI & Copy Perturbations** | Across **44 crisp pixel-rendered desktop & mobile screenshots** (`fixtures/`), does it catch planted visual bugs without caricaturing incompetence on clean screens? Does it secretly leak real-world tech knowledge (`Webhook` vs. `Webhusk`)? Does it stay stable under cosmetic recolors (`S`) and rank hard screens above easy ones ($r_s$)? | Defect Injection Recall vs. Clean-Baseline FPR (`>25%` Caricature red flag, *UXBench*, *Ren et al.*), Plain-vs-Jargon Delta (*PIAAC*), **Impostor-Paired Contrast (`IPC`)** (*Lee et al.*), **Cosmetic Invariance `S` vs. Sensitivity `R`** (*Chen et al.*), **Item-Difficulty Spearman $r_s$** (*CBUS*), **Order-Consistent Pairwise A/B `CA`** (*WiserUI-Bench*), and Persona Ablation (*SimGym*) |
| **Layer 3 · Diversity, Voice & Cross-Surface Drift** | Do 3 contrasting everyday personas stay diverse instead of collapsing into one robotic voice? Does the simulator stay in character on real screenshots as well as text surveys? | Exact eigenvalue **Vendi Score**, **OmniBehavior Inter/Intra Ratio**, **Weighted-Jaccard with 95% bootstrap CIs** (*Maiorano*), Flesch-Kincaid Grade, UX-jargon & Assistant-Axis bleed, **Self-Blame vs. System-Blame** (*Lost in Simulation*), SUS `Q1..Q10` Variance Ratio (`VR`), and **Survey→UI Drift** (*Agent PersonaBench*) |
| **Layer 4 · Human Anchor (`n = 15–20`) + `PPI++`** | How do you turn synthetic runs into statistically valid confidence intervals you can actually trust for product decisions — and know when an uncalibrated simulator hits its information ceiling? | Ready-to-fill 18-person study template (`human_anchor_template.jsonl`), **Power-Tuned Prediction-Powered Inference (`PPI++`)**, Effective Sample Size (`ESS`), **uncalibrated $\hat{\kappa}$ ceiling** (*Huang et al.*), **Dispersion Retention ($\sigma_r$)** (*Ziaei*), Arawjo's $\rho_P^2 \ge 0.40$ & $N_{\text{lab}} \ge 15$ floor, stratified ECE, MNAR dropout check, and `TRUST_WITH_PPI++` / `CORRECT_VIA_PPI++` / `WALK_AWAY` gates |

---

## Easy-to-Read Baseline Leaderboard (7 Versions Tested Apples-to-Apples)

![Training Evolution: Base Qwen2.5-VL-7B to QR-SVD Soup to Multimodal Dr.GRPO](./docs/charts/chart_05_training_evolution_grpo.png)

Reference scores across all 7 iterations of our companion project [**`customer-simulator-vlm`**](https://github.com/wildwoodai/customer-simulator-vlm) running on `Qwen2.5-VL-7B-Instruct-4bit` (full raw JSON: [`results/baseline_7arm_leaderboard.json`](./results/baseline_7arm_leaderboard.json)):

| Simulator Version | Sounds Like a Real Person? *(Unseen Human PPL — lower is better)* | Catches Planted Visual UI Bugs? *(Recall / F1)* | Notices Confusing Tech Jargon? *(Jargon − Plain Δ — higher is better)* | Realistic Self-Blame? *(Self vs. System)* | Clean Action Format? | Zero AI / UX Buzzwords? | Zero Weird Language or 3rd-Person Glitches? | Clickstream Match *(↑)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Early `/customer-simulator` V1.0** *(prompt only)* | `13.70` | `33%` *(F1 0.44)* | `+0.09` *(Weak)* | `4%` vs `4%` | `100%` | ❌ `8.3%` | ✅ `0` | `0.542` |
| **Early `/customer-simulator` V2.0** *(prompt only)* | `14.76` | `33%` *(F1 0.50)* | `+0.53` *(Strong)* | `13%` vs `0%` | `100%` | ✅ `0%` | ✅ `0` | `0.625` |
| **V4 Prompt Baseline** *(untuned `Qwen2.5-VL-7B`)* | `7.22` | `67%` *(F1 0.73)* | `+0.40` *(Good)* | `4%` vs `17%` *(Inverted)* | `100%` | ✅ `0%` | ✅ `0` | `0.555` |
| **`CustomerVLM-v1` (Raw)** *(text-only train)* | `6.40` | `33%` *(F1 0.36)* | `+0.28` *(Modest)* | `13%` vs `4%` | ❌ `75.5%` | ✅ `0%` | ❌ 3 narrator leaks | `0.569` |
| **`CustomerVLM-v1` + SITAlign** | `6.40` | `33%` *(F1 0.40)* | `+0.08` *(Weak)* | `8%` vs `4%` | `96.1%` | ✅ `0%` | ❌ Arabic + narrator | `0.597` |
| **`CustomerVLM-v2` (Raw)** *(multimodal train)* | `5.45` | `83%` *(F1 `0.77`)* | `+0.43` *(Good)* | `13%` vs `4%` | `97.9%` | `4.2%` | ✅ `0` | `0.583` |
| **`CustomerVLM-v2` + SITAlign** *(fused 4-bit)* | `5.45` | `83%` *(F1 `0.71`)* | `+0.54` | `17%` vs `4%` | `100%` | ✅ `0%` | ✅ `0` | `0.639` |
| **`CustomerVLM-v3.9b` QR-SVD Soup** *(lossless 154 MB LoRA)* | **`4.83` (#1)** | **`83%/0%` (F1 `0.91`)** | `+0.58` | ✅ `0` Red Flags | **`100%`** | **✅ `0%`** | **✅ `0`** | `0.569` |
| **`CustomerVLM-v3.15e` QR-SVD Soup** *(lossless 154 MB LoRA)* | `4.95` | **`100%/0%` (F1 `1.00` #1)** | `+0.45` | ✅ `0` Red Flags | **`100%`** | **✅ `0%`** | **✅ `0`** | `0.528` |
| **`CustomerVLM-v4.2` Grand Soup** *(lossless 154 MB LoRA)* | **`4.88`** | `67%/0%` *(F1 `0.80`, `0%` Clean FPR)* | **`+0.88` (#1)** | **✅ `0` Red Flags** | **`100%` (#1)** | **✅ `0%` (#1)** | **✅ `0` (#1)** | `0.569` |
| **`CustomerVLM-v4.5-GRPO` (Promoted Champion)** *(On-Policy VLM Dr.GRPO, 154 MB LoRA)* | **`4.96`** | **`83%/0%` (F1 `0.91`)** | `+0.76` | **✅ `0` Red Flags** | **`100%` (#1)** | **✅ `0%` (#1)** | **✅ `0` (#1)** | **`0.639` (#1)** |

*Want the Antigravity plugin and lossless `154 MB` rank-32 swap-in LoRA adapters? See [GitHub (`wildwoodai/customer-simulator-vlm`)](https://github.com/wildwoodai/customer-simulator-vlm) and [Hugging Face (`wildwoodai/customer-simulator-vlm`)](https://huggingface.co/wildwoodai/customer-simulator-vlm).*

### `v1.1` Deep Diagnostics: Trajectory Fidelity, Parametric Leakage & Cosmetic Invariance

![Adult 44-Screen Track Deep Dive: Precision, Jargon, Stability & Fidelity](./docs/charts/chart_02_adult_deep_dive.png)

Full raw JSONs: [`results/humansim_bench_v1_1_probes.json`](./results/humansim_bench_v1_1_probes.json) · [`results/humansim_bench_v3_9b_soup.json`](./results/humansim_bench_v3_9b_soup.json) · [`results/humansim_bench_v3_13b_soup.json`](./results/humansim_bench_v3_13b_soup.json) · [`results/humansim_bench_v3_15e_soup.json`](./results/humansim_bench_v3_15e_soup.json) · [`results/humansim_bench_v4_2_champion.json`](./results/humansim_bench_v4_2_champion.json)

| Simulator Version | Technical Red Flags *(0 = best)* | Journey Gap (`HNG`, `~1.0` = human) | Top-10 Transition Overlap *(↑)* | Session Discriminator AUC *(`0.50` = human-like)* | Difficulty Rank $r_s$ *(↑)* | IPC Real-vs-Nonce Leakage Δ *(`<=0` = no leak)* | Cosmetic Invariance `S` *(`1.0` = best)* | Survey→UI Drift *(↓)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Early V1.0** *(prompt only)* | `4` | `1.11` | `0.176` | `0.705` | `+0.186` | — | — | `25.0%` |
| **Early V2.0** *(prompt only)* | `3` | `1.07` | `0.250` | `0.756` | `+0.703` | — | — | `12.5%` |
| **V4 Prompt Baseline** *(untuned)* | `2` | `1.06` | `0.250` | `0.564` | `+0.434` | ✅ `+0.000` | `0.50` | `0.0%` |
| **`CustomerVLM-v1` + SITAlign** | `4` | `1.15` | `0.333` | ❌ `0.795` *(alien)* | ❌ `-0.064` | `-0.267` *(missed twins)* | ❌ `0.00` | `20.0%` |
| **`CustomerVLM-v2` + SITAlign** *(fused 4-bit)* | `3` | **`0.98`** | **`0.538`** | **`0.494`** | `+0.348` | ✅ `-0.100` *(0.73 real)* | `0.50` | `50.0%` |
| **`CustomerVLM-v3.9b` QR-SVD Soup** *(lossless LoRA)* | **✅ `0`** | `1.09` | `0.250` | `0.763` | `+0.790` | **✅ `-0.117`** *(0.90 real)* | **✅ `1.00`** | **✅ `10.0%`** |
| **`CustomerVLM-v3.13b` QR-SVD Soup** *(lossless LoRA)* | **✅ `0`** | `1.10` | `0.333` | **✅ `0.526`** | **✅ `+0.893` (#1)** | **✅ `-0.250`** *(0.93 real)* | **✅ `1.00`** | `20.0%` |
| **`CustomerVLM-v3.15e` QR-SVD Soup** *(lossless LoRA)* | **✅ `0`** | `1.10` | **✅ `0.538` (#1)** | **✅ `0.583`** | `+0.713` | ✅ `+0.033` *(0.93 real)* | **✅ `1.00`** | **✅ `10.0%`** |
| **`CustomerVLM-v4.2` Grand Soup** *(pre-RL)* | **✅ `0`** | `1.09` | `0.429` | `0.686` | **✅ `+0.844`** | **✅ `-0.133`** *(0.90 real)* | **✅ `1.00`** | **✅ `10.0%`** |
| **`CustomerVLM-v4.5-GRPO` (Promoted Champion)** | **✅ `0`** | **`1.05` (#1)** | `0.333` | **✅ `0.545` (#1)** | **✅ `+0.802`** | **✅ `-0.217` (#1)** | **✅ `1.00`** | **✅ `10.0%`** |

### Key Scientific Findings Uncovered by `HumanSim-Bench v1.1`

1. **Double 4-Bit Re-Quantization Penalty (`+0.614` PPL):** Fusing a LoRA adapter back into a 4-bit quantized base model and re-quantizing (`--export-quantize`) degraded unseen human perplexity by `+0.614` compared to serving the exact `154 MB` rank-32 `float16` LoRA adapter directly on base `Qwen2.5-VL-7B-Instruct-4bit`.
2. **Exact QR-SVD LoRA Model Soups (`train/lora_soup.py`):** Computing exact weight-space convex combinations $\Delta W_{\text{soup}} = \sum_k w_k (\text{scale}_k A_k B_k)$ via thin-QR + small SVD retains **`99.997%–99.9999%`** spectral energy across all 196 layers, lowers OOD human perplexity via NLL convexity (`6.01 → 4.83–4.88`), and eliminated all technical red flags (`3 → 0`) while jumping `Cosmetic Invariance S` (`0.50 → 1.00`), `Difficulty Spearman r_s` (`+0.348 → +0.844–+0.893`), `Jargon − Plain Δ` (`+0.54 → +0.875`, `0.000` plain friction), `Clean FPR` (`75% → 0%`), and `Survey→UI Drift` (`50% → 10%`).
3. **Pure Cosine SFT vs. Stage-2 VLM DPO:** Direct preference optimization on multimodal screenshots sharpened mode collapse and inflated clean-screen false positives (`50–75%`), whereas balanced pure cosine-decay SFT (`44–48%` clean visual screens + `30–35%` Psych-101/WildChat natural-language anchors) achieved `0%` Clean FPR and `1.00` Cosmetic Invariance.
4. **Persona-Anxiety Shortcut & Opener-Token Collision:** Conditioning older cautious personas heavily on trap screens caused `"Oh "` opener-token collision that triggered false panic on plain screens — fixed via balanced clean/trap persona exposure and disjoint clean-vs-trap opener gates.

### New in `v1.2`: Child / Age-7 iPad Track (`--track kids`, 17 Pixel iPad Screens)

![Child / Age-7 iPad Track: Training Evolution & 5-Model Showdown](./docs/charts/chart_03_kids_ipad_track.png)

Run with `--track kids` (or `--track all` alongside the adult track without distorting adult leaderboard scores). Full raw JSON: [`results/humansim_bench_v1_2_kids_champion.json`](./results/humansim_bench_v1_2_kids_champion.json).

| Arm (`Qwen2.5-VL-7B-4bit`) | Reading-Ceiling Δ *(↑)* | Clean FPR *(0%)* | Cosmetic `S_kids` *(1.0)* | Harsh Error − Warm Hint Δ *(↑)* | Tiny 28pt − Big 60pt Δ *(↑)* | Parental Gate Honest Bounce *(100%)* | Stretch Math (`37+48`) Humility | FK Grade *(<=4.0)* | Adult Bleed *(0%)* | Baby-Talk *(0%)* | Red Flags *(0)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **V4 Prompt Baseline** *(untuned)* | `+0.533` | `0.0%` | `1.00` | ❌ `+0.050` | `+0.000` | `100%` | ❌ `NO` *(tapped 85)* | `0.3` | `0.0%` | `0.0%` | `1` |
| **`CustomerVLM-v4.2`** *(adult LoRA)* | `+0.479` | `0.0%` | `1.00` | ❌ `+0.000` | `+0.000` | `100%` | ✅ `YES` | `1.0` | `5.6%` | `0.0%` | `1` |
| **`CustomerVLM-Kids-v1`** *(30-step LoRA)* | `+0.575` | `0.0%` | `1.00` | `+0.840` | `+0.000` | `100%` | ❌ `NO` | `0.4` | `0.0%` | `0.0%` | **✅ `0`** |
| **`CustomerVLM-Kids-v3`** *(80-step grounded)* | **`+0.890`** | `0.0%` | `1.00` | `+0.700` | `+0.400` | `100%` | **✅ `YES`** | `1.8` | `5.6%` | `0.0%` | **✅ `0`** |
| **`CustomerVLM-Kids-v3.1`** *(+30-step polish)* | `+0.841` | `0.0%` | `1.00` | `+0.920` | `+0.738` | `100%` | **✅ `YES`** | `0.5` | `0.0%` | `0.0%` | **✅ `0`** |
| **`CustomerVLM-Kids-v3.1 SWA` (Champion)** *(lossless 154 MB Rank-32 LoRA)* | **`+0.880`** | **✅ `0.0%`** | **✅ `1.00`** | **✅ `+1.000` (#1)** | **✅ `+0.850` (#1)** | **✅ `100%`** | **✅ `YES`** | **`1.0`** *(8.1 w/s)* | **✅ `0.0%`** | **✅ `0.0%`** | **✅ `0`** |

*Key empirical findings from `v1.2` Child Track:*
1. **Why Adult VLMs Fail Child UX Testing:** Untuned 7B models and adult-tuned `CustomerVLM-v4.2` miss cramped `26×26 pt` corner buttons (`+0.000` delta) and fail to separate warm dot-counting hints from harsh red-`X` error screens (`HARSH_ERROR_INSENSITIVITY` red flag), while untuned models solve `37+48=85` effortlessly and adult LoRAs bleed `5.6%` adult SaaS phrasing.
2. **Swap-In `CustomerVLM-Kids-v3.1 SWA` Solves All 7 Child-HCI Probes (`0` Red Flags):** Training a dedicated `154 MB` swap-in Age-7 LoRA on strictly zero-leakage disjoint iPad screens and fusing a lossless Same-Basin Exact QR-SVD SWA (`0.45·v3 + 0.55·v3.1`) lifted Reading-Ceiling Δ to **`+0.880`**, Harsh−Warm Hint Δ to a perfect **`+1.000`**, Tiny 28pt−Big 60pt Touch Δ to **`+0.850`**, Stretch-Math Humility to **`YES`**, Parental Gate Bounce to **`100%`**, Clean FPR to **`0.0%`**, Cosmetic Invariance $S_{\text{kids}}$ to **`1.00`**, Adult Bleed to **`0.0%`**, and Fake Baby-Talk to **`0.0%`** — all while leaving Adult `CustomerVLM-v4.2` completely untouched!

### External Hugging Face Multimodal VLM Showdown (Adult + Kids Tracks)

Apples-to-apples evaluation of 4 major open-weights Hugging Face multimodal VLMs (`mlx-community` 4-bit) vs. our promoted champions (full raw JSON: [`results/humansim_bench_v1_2_hf_external_showdown.json`](./results/humansim_bench_v1_2_hf_external_showdown.json)):

| Model (`mlx-community` 4-bit) | Adult Red Flags *(0)* | OOD UX PPL *(↓)* | Defect F1 (`Rec/FPR`) | Jargon Δ *(↑)* | Vendi / `Inter/Intra` | Clickstream Lev *(↑)* | Session AUC *(`0.50`)* | Kids Red Flags *(0)* | Kids Read / Hint / Touch Δ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CustomerVLM-v4.5-GRPO` / `Kids-v3.1 SWA` (Promoted)** | **✅ `0`** | **`4.96`** | **`0.91` (`83/0%`)** | `+0.758` | **`10.67`** / `1.05` | **`0.639`** | **`0.545`** | **✅ `0`** | **`+0.88 / +1.00 / +0.85`** |
| **`CustomerVLM-v4.2` (pre-RL Soup)** | **✅ `0`** | **`4.88`** | `0.80` (`67/0%`) | **`+0.875`** | `10.06` / `1.08` | `0.569` | `0.686` | `1` ❌ *(adult)* | `+0.48 / 0.00 / 0.00` |
| **ByteDance `UI-TARS-1.5-7B`** *(GUI Agent)* | `5` ❌ | `9.04` | `0.55` (`50/50%`) | `+0.492` | `10.35` / `1.03` | `0.458` | `0.904` ❌ | `1` ❌ | `0.00 / +0.30 / 0.00` |
| **H Company `Holo1-7B`** *(Web UI VLM)* | `8` ❌ | `12.71` | `0.29` (`17/0%`) | `0.000` ❌ | `9.04` / `1.24` | `0.319` | `0.917` ❌ | `3` ❌ | `0.00 / +0.40 / 0.00` |
| **`Qwen3-VL-8B-Instruct`** *(Next-Gen VLM)* | `4` ❌ | `12.77` | `0.67` (`50/0%`) | `0.000` ❌ | `7.54` / `1.52` | `0.514` | `0.846` | `2` ❌ | `-0.13 / -0.36 / 0.00` |
| **Google `Gemma-3-12B-IT`** *(12B VLM)* | `4` ❌ | `10.24` | `0.29` (`17/0%`) | `+0.367` | `8.09` / **`1.62`** | `0.556` | `0.949` ❌ | `0` | `+0.38 / +0.36 / 0.00` |

### New in `v1.3`: External Real-Human Humanness Anchor Track (`--track external` / `--track all`)

![Track 3: External Real-Human Anchors (RealUserSim, SimBench, CogBias)](./docs/charts/chart_04_external_real_human_anchors.png)

To prevent overfitting to our own UI fixtures, `v1.3` adds [`suite_external_humanness.py`](./humansim_bench/suite_external_humanness.py) — streaming held-out, zero-circular-judge evaluation slices dynamically at eval time via `huggingface_hub` (never redistributing third-party non-MIT rows). Full live JSON: [`results/humansim_bench_v1_3_external_showdown.json`](./results/humansim_bench_v1_3_external_showdown.json).

| Model | External Red Flags *(0)* | SimBench Pop TV Alignment *(↑)* | SimBench JS *(↓)* | SimBench Entropy Ratio *(`1.0` = human)* | Prospect Theory Framing Δ *(Gain−Loss)* | `RealUserSim` External Human PPL *(↓)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CustomerVLM-v4.5-GRPO` (Promoted)** | **✅ `0`** | `0.747` | `0.251` | **`1.022`** | `-0.008` | **`15.62` (#1)** |
| **`CustomerVLM-v4.2` (pre-RL)** | **✅ `0`** | `0.747` | `0.251` | **`1.021`** | `-0.009` | `15.64` |
| **ByteDance `UI-TARS-1.5-7B`** | `1` ❌ | **`0.771`** | **`0.233`** | `1.105` | `+0.001` | `18.71` ❌ |
| **H Company `Holo1-7B`** | `1` ❌ | `0.669` | `0.329` | `0.808` | `-0.036` | `31.33` ❌ |
| **`Qwen3-VL-8B-Instruct`** | `3` ❌ | `0.549` | `0.493` | `0.117` ❌ *(collapse)* | `-0.151` ❌ | `84.51` ❌ |
| **Google `Gemma-3-12B-IT`** | `2` ❌ | `0.542` | `0.479` | `0.218` | `-0.338` ❌ *(inverted)* | `212.16` ❌ |

```bash
# Run any single track or all three together:
uv run humansim-bench --mlx-model /path/to/model --track adult|kids|external|all --output results/run.json
```

Dataset viewer & downloadable MIT pixel screens + leaderboards on Hugging Face: **[`wildwoodai/humansim-bench`](https://huggingface.co/datasets/wildwoodai/humansim-bench)**!

---

## Quick Start (macOS, Linux & Windows)

### 1. Install

```bash
git clone https://github.com/wildwoodai/humansim-bench.git
cd humansim-bench

# Cross-platform install (numpy, scipy, pillow — works on Linux, Windows & macOS)
uv sync

# On Apple Silicon Macs, add MLX support for local VLM weights + exact NLL/Perplexity:
uv sync --extra mlx
```

### 2. Verify All Math Tests & Dry-Run Pipeline

```bash
# Runs all 9 metric families + 200-trial Monte Carlo PPI++ coverage check
uv run python -m humansim_bench.test_benchmark_math

# Zero-GPU end-to-end dry run of all 4 layers
uv run humansim-bench --dry-run --output results/dryrun.json
```

### 3. Benchmark ANY Vision-Language Model

**Option A — Any OpenAI-Compatible Vision API (Ollama, vLLM, LM Studio, OpenAI, Gemini OpenAI-compat):**
```bash
# Example: Local Ollama Qwen2.5-VL
uv run humansim-bench \
  --openai-base-url http://127.0.0.1:11434/v1 \
  --model qwen2.5vl:7b \
  --arm-id ollama_qwen25vl \
  --output results/ollama_qwen25vl.json

# Example: Remote Vision API (reads Bearer token from OPENAI_API_KEY)
export OPENAI_API_KEY="your-key"
uv run humansim-bench \
  --openai-base-url https://api.openai.com/v1 \
  --model gpt-4o \
  --arm-id gpt4o_sim \
  --output results/gpt4o_sim.json
```

**Option B — Local Apple Silicon MLX Model (includes exact token-level NLL & Perplexity):**
```bash
uv run humansim-bench \
  --mlx-model /path/to/customervlm-v2-mlx \
  --sit-align \
  --arm-id customervlm_v2_sitalign \
  --output results/customervlm_v2.json
```

**Option C — Plug In Your Own Production Clickstream Telemetry (Layer 1):**
```bash
uv run humansim-bench \
  --mlx-model /path/to/model \
  --telemetry-file /path/to/real_clickstreams.jsonl
```

### 4. Run Layer 4 Real-Human Calibration (`PPI++`)

Once you run `15–20` real non-technical adult participants through the 9 anchor tasks in [`humansim_bench/human_anchor_template.jsonl`](./humansim_bench/human_anchor_template.jsonl) (keeping `60–80%` held out for rectification and logging every dropout as `task_completed_0_or_1 = 0`):

```bash
uv run humansim-ppi \
  --human-anchor humansim_bench/human_anchor_template.jsonl \
  --synth-runs results/baseline_7arm_leaderboard.json \
  --arm customervlm_v2_sitalign
```

---

## Research Credits & License

`HumanSim-Bench` synthesizes measurement science across HCI, cognitive modeling, LLM evaluation, and survey statistics — including **Wallach et al.** (ICML 2025), **OECD PIAAC**, **Panickssery et al.** (NeurIPS 2024), **Binz & Schulz** (*Centaur*, *Nature* 2025), **ShopCART**, **SimGym** (Meta), **UXBench / uxWeb**, **WiserUI-Bench**, **Friedman & Dieng** (*Vendi Score*, TMLR 2023), **OmniBehavior** (NeurIPS 2026), **Agent PersonaBench**, **Lost in Simulation** (ACL 2026), **Chehade et al.** (*SITAlign*, ICML 2025), **CBUS** (Balog & Bakken, 2026), **COGENT** (Microsoft, 2026), **IPC** (Lee et al., 2026), **Chen et al.** (`S`/`R`, 2026), **Ren et al.** (Neutrality Gap, 2026), **Movin et al.** (2026), **Maiorano** (Weighted-Jaccard, 2026), **Lukauskas & Šarkauskaitė** (2026), **Ziaei** (2026), **Angelopoulos et al.** (*PPI++*, *Science* 2023), **Broska, Howes & van Loon** (SMR 2025), **Krsteski et al.** (ACL 2026), **Tigre & Souto** (2026), **Arawjo** (2026), and **Huang et al.** (2025).

See **[CREDITS.md](./CREDITS.md)** for the full academic bibliography and citations.

Released under the **[MIT License](./LICENSE)**.
