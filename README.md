# HumanSim-Bench v1.1

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)](./pyproject.toml)
[![Companion Model & Plugin](https://img.shields.io/badge/Plugin%20%26%20Model-CustomerVLM--v2-green)](https://github.com/wildwoodai/customer-simulator-vlm)

**An open-source, 4-layer benchmark for testing whether an AI model truly behaves like an everyday human app user — without ever letting an AI grade its own homework.**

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

Reference scores across all 7 iterations of our companion project [**`customer-simulator-vlm`**](https://github.com/wildwoodai/customer-simulator-vlm) running on `Qwen2.5-VL-7B-Instruct-4bit` (full raw JSON: [`results/baseline_7arm_leaderboard.json`](./results/baseline_7arm_leaderboard.json)):

| Simulator Version | Sounds Like a Real Person? *(Unseen Human PPL — lower is better)* | Catches Planted Visual UI Bugs? *(Recall / F1)* | Notices Confusing Tech Jargon? *(Jargon − Plain Δ — higher is better)* | Realistic Self-Blame? *(Self vs. System)* | Clean Action Format? | Zero AI / UX Buzzwords? | Zero Weird Language or 3rd-Person Glitches? | Clickstream Match *(↑)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Early `/customer-simulator` V1.0** *(prompt only)* | `13.70` | `33%` *(F1 0.44)* | `+0.09` *(Weak)* | `4%` vs `4%` | `100%` | ❌ `8.3%` | ✅ `0` | `0.542` |
| **Early `/customer-simulator` V2.0** *(prompt only)* | `14.76` | `33%` *(F1 0.50)* | `+0.53` *(Strong)* | `13%` vs `0%` | `100%` | ✅ `0%` | ✅ `0` | `0.625` |
| **V4 Prompt Baseline** *(untuned `Qwen2.5-VL-7B`)* | `7.22` | `67%` *(F1 0.73)* | `+0.40` *(Good)* | `4%` vs `17%` *(Inverted)* | `100%` | ✅ `0%` | ✅ `0` | `0.555` |
| **`CustomerVLM-v1` (Raw)** *(text-only train)* | `6.40` | `33%` *(F1 0.36)* | `+0.28` *(Modest)* | `13%` vs `4%` | ❌ `75.5%` | ✅ `0%` | ❌ 3 narrator leaks | `0.569` |
| **`CustomerVLM-v1` + SITAlign** | `6.40` | `33%` *(F1 0.40)* | `+0.08` *(Weak)* | `8%` vs `4%` | `96.1%` | ✅ `0%` | ❌ Arabic + narrator | `0.597` |
| **`CustomerVLM-v2` (Raw)** *(multimodal train)* | **`5.45` (#1)** | **`83%` (F1 `0.77` #1)** | `+0.43` *(Good)* | `13%` vs `4%` | `97.9%` | `4.2%` | ✅ `0` | `0.583` |
| **`CustomerVLM-v2` + SITAlign** *(Recommended)* | **`5.45` (#1)** | **`83%`** *(F1 `0.71`)* | **`+0.54` (#1)** | **`17%` vs `4%` (#1)** | **`100%` (#1)** | **✅ `0%` (#1)** | **✅ `0` (#1)** | **`0.639` (#1)** |

*Want the Antigravity plugin and downloadable `CustomerVLM-v2` weights (`4.5 GB`, 4-bit MLX)? See [`wildwoodai/customer-simulator-vlm`](https://github.com/wildwoodai/customer-simulator-vlm).*

### `v1.1` Deep Diagnostics: Trajectory Fidelity, Parametric Leakage & Cosmetic Invariance

Full raw JSON: [`results/humansim_bench_v1_1_probes.json`](./results/humansim_bench_v1_1_probes.json)

| Simulator Version | Journey Gap (`HNG`, `~1.0` = human) | Top-10 Transition Overlap *(↑)* | Session Discriminator AUC *(`0.50` = human-like)* | Difficulty Rank $r_s$ *(↑)* | IPC Real-vs-Nonce Leakage Δ *(`<=0` = no leak)* | Cosmetic Invariance `S` *(`1.0` = best)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Early V1.0** *(prompt only)* | `1.11` | `0.176` | `0.705` | `+0.186` | — | — |
| **Early V2.0** *(prompt only)* | `1.07` | `0.250` | `0.756` | **`+0.703` (#1)** | — | — |
| **V4 Prompt Baseline** *(untuned)* | `1.06` | `0.250` | `0.564` | `+0.434` | ✅ `+0.000` | `0.50` |
| **`CustomerVLM-v1` + SITAlign** | `1.15` | `0.333` | ❌ `0.795` *(alien)* | ❌ `-0.064` | `-0.267` *(missed twins)* | ❌ `0.00` |
| **`CustomerVLM-v2` (Raw)** | `1.01` | `0.429` | `0.538` | `+0.426` | — | — |
| **`CustomerVLM-v2` + SITAlign** | **`0.98` (#1)** | **`0.538` (#1)** | **`0.494` (#1)** | `+0.348` | **✅ `-0.100`** *(0.73 real)* | `0.50` |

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
