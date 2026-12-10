# Research Credits & Academic Bibliography (`HumanSim-Bench`)

`HumanSim-Bench` is released under the **MIT License** (`LICENSE`) and operationalizes evaluation methodologies from the following peer-reviewed papers, empirical adult-skills surveys, and open benchmarks:

## 1. Measurement Framework & Non-Circular Evaluation
- **Hanna Wallach, Meera Desai, A. Feder Cooper, Angelina Wang et al.** — *Position: Evaluating Generative AI Systems Is a Social Science Measurement Challenge* (ICML 2025, arXiv:2502.00561). Structures our 4-Level Construct Validity Scorecard (Conceptualization, Operationalization, Statistical Robustness, Ecological Validity).
- **Arjun Panickssery, Samuel R. Bowman & Shi Feng** — *LLM Evaluators Recognize and Favor Their Own Generations* (NeurIPS 2024). Directly motivates our zero circular LLM-as-a-judge design.
- **Marcel Binz & Eric Schulz** (*Helmholtz Munich / Max Planck Institute*) — *Centaur: A Foundation Model of Human Cognition* (*Nature*, 2025) & `Psych-101` (Apache 2.0). Grounds Section 3.1 Distributional NLL and Perplexity scoring on held-out human behavioral choices.

## 2. Target Population Calibration (Everyday Non-Technical Adults)
- **OECD / NCES** — *Survey of Adult Skills (PIAAC, Cycle 1 & Cycle 2, 2023/2024)*: Empirical distribution of U.S. high-school-diploma adult literacy and problem-solving in technology-rich environments.
- **Nielsen Norman Group (NN/G)** — *Writing for Lower-Literacy Users* & *The Distribution of Users' Computer Skills*: Narrow visual-field scanning, buried sidebar controls, search retries, and dramatic plain-language task-success gains.
- **Steve Krug** — *Don't Make Me Think!* (Satisficing and real-world web skimming).
- **John Brooke** (System Usability Scale — SUS) & **Aaron Bangor, Philip Kortum & James Miller** (Empirical human SUS distribution norms, `SD ≈ 17.5`).

## 3. Layer 1 — Production Telemetry & Clickstream Replay
- **ShopCART** (2025/2026) & **Shop-R1** — Empirical browser abandonment rates, low filter usage (~1.8%), and macro-action clickstream calibration.
- **SimGym** (Meta, arXiv:2602.01443) — Traffic-grounded browser agents, offline A/B direction alignment, and persona/memory ablation testing.
- **OmniBehavior** (NeurIPS 2026) — Clickstream trajectory comparison and inter-user vs. intra-user behavioral distance metrics.

## 4. Layer 2 — Controlled UI & Copy Perturbations
- **UXBench / uxWeb / Avenir-UX** (arXiv:2604.09581, arXiv:2604.26020) — Planted defect injection recall vs. clean-baseline false-positive rate and report-conditioned actionability.
- **WiserUI-Bench** — Order-Consistent Pairwise UI A/B Accuracy (`CA`) and position-bias flip diagnostics across swapped `(A, B)` / `(B, A)` pairs.
- **Ruican Zhong, David W. McDonald & Gary Hsieh** (*University of Washington*) — *Synthetic Cognitive Walkthrough* (CHI 2026, arXiv:2512.03568): Pixel-only visual grounding without DOM cheating.

## 5. Layer 3 — Diversity, Voice, Attribution & Cross-Surface Drift
- **Dan Friedman & Adji Bousso Dieng** — *The Vendi Score: A Diversity Evaluation Metric for Machine Learning* (TMLR 2023). Exact eigenvalue semantic diversity kernel detecting mode collapse.
- **Agent PersonaBench** — Cross-surface adherence drift contrasting static text survey answers against live visual UI behavior.
- **Lost in Simulation** (ACL 2026, `2026.acl-long.2192`) — Human–LLM Expected Calibration Error (`ECE`) and human self-blame vs. LLM system-blame attribution inversion.
- **Tarek Naous, Philippe Laban, Mustafa Omer Gul, Tanya Goyal, Wei Xu & Jennifer Neville** — *UserLM / UserLM-2.0* (arXiv:2510.06552, arXiv:2610.31512): Diagnosing RLHF Assistant Bias.
- **Kang et al.** (*UC Berkeley*, 2026) — *Assistant-Axis* voice diagnostics; **Myra Cheng, Dan Jurafsky et al.** (*ELEPHANT*, 2025); **Angelina Wang, Jamie Morgenstern & John P. Dickerson** (*Nature Machine Intelligence*, 2025).
- **Shirley Wu, Diyi Yang, Jure Leskovec, James Zou et al.** — *HumanLM* (2026); **Mohamad Chehade et al.** — *SITAlign* (ICML 2025).

## 6. Layer 4 — Small Human Anchor & Statistical Rectification (`PPI++`)
- **Anastasios N. Angelopoulos, Stephen Bates, Clara Fannjiang, Michael I. Jordan & Tijana Zrnic** — *Prediction-Powered Inference (`PPI` / `PPI++`)* (*Science*, 2023).
- **David Broska, Michael Howes & Austin van Loon** — *The Mixed Subjects Design* (*Sociological Methods & Research*, 2025).
- **Krsteski et al.** — *Valid Survey Simulations with Limited Human Data* (ACL 2026, arXiv:2510.11408): 60–80% human budget allocation to held-out rectification.
- **Tigre & Souto** — *When Can You Trust Your Synthetic Users?* (arXiv:2609.13148): Operational `Trust / Correct / Walk Away` gates and MNAR dropout auditing.
- **Ian Arawjo** (arXiv:2609.35815), **Huang, Wu & Wang** (arXiv:2502.17773), and **Misra** (arXiv:2512.01107): Establish our $\rho_P^2 \ge 0.40$ & $N_{\text{lab}} \ge 15$ calibration floor, uncalibrated **Effective Human Sample Size ceiling ($\hat{\kappa}$)**, and high-IRR LLM-judge Type I error warnings.

## 7. `HumanSim-Bench v1.1` Wave 1–5 Extensions (Leakage, Trajectory Fidelity, Invariance & Dispersion)
- **Lee et al.** — *Impostor-Paired Contrast (`IPC`)* (arXiv:2610.39939): Tests parametric knowledge leakage across real obscure technical jargon (`Webhook`, `JSON`, `2FA TOTP`) vs. morphologically matched fabricated nonce twins (`Webhusk`, `JRON`, `2FA TOPT`).
- **Krisztian Balog & Nolwenn Bakken** — *Cognitively-Bounded User Simulators (`CBUS`)* (arXiv:2608.30033) & **Tiancheng Hu & Paul Röttger** — *SimBench* (arXiv:2510.17516): Paradox of Model Scaling, bounded working-memory propositions, and **Item-Difficulty Spearman Rank Correlation ($r_s$)**.
- **Microsoft Research (`COGENT`)** (arXiv:2611.31559) & **Ruican Zhong et al.** (CHI 2026): **Human-Normalized Gap (`HNG`)** trajectory distance and bounded perception/memory architectures.
- **Chen et al.** (arXiv:2608.24419) & **Ren et al.** (*Neutrality Gap*, arXiv:2609.35036; **Gupta et al.**, 2023): **Construct-Preserving Cosmetic Invariance (`S`)** vs. **Construct Sensitivity (`R`)** and `Clean FPR > 25%` caricatured-incompetence diagnostics.
- **Movin et al.** — *Same Outcomes, Different Journeys* (arXiv:2604.07929): **Transition Top-k Jaccard** and **Step-Count Wasserstein-1 ($W_1$)** catching alien navigation hidden beneath matched success rates.
- **Maiorano** — *Proxy-Validated UX Micro-Simulations* (arXiv:2608.13563): **Weighted-Jaccard with bootstrap 95% CIs** replacing misleading unweighted top-k Jaccard.
- **Lukauskas & Šarkauskaitė** (arXiv:2608.14606) & **Suchecki & Florès** (arXiv:2611.27449): Leave-One-Out **Session Discriminator ROC-AUC** and psychometric over-determination audits.
- **Namazova et al.** (arXiv:2508.07887) & **Ziaei** (arXiv:2609.25760): Predictive-vs-generative schism (*Centaur* open-loop rollouts) and **Dispersion Retention ($\sigma_r$)** collapse under SFT/DPO/GRPO.
- **Kang et al.** (*Tandem Models*, arXiv:2609.22607), **Armstrong & Mindermann** (2017), and **Skalse & Abate** (2024): Structural roadmap for bounded-rationality simulation without IRL non-identifiability or consensus collapse.

### External Real-Human Anchors (`v1.3` — Streamed Dynamically at Eval Time, Zero Redistribution)
- **Hu & Collier** (*SimBench*, [`pitehu/SimBench`](https://huggingface.co/datasets/pitehu/SimBench), `CC-BY-NC-SA-4.0`): Empirical human population response distributions across 20 datasets (`Choices13k`, `OpinionQA`, `MoralMachine`, `OSPsychBig5`, `ChaosNLI`).
- **Kahneman & Tversky** (1979) & **Katsumasay** ([`katsumasay/cog-bias-bench`](https://huggingface.co/datasets/katsumasay/cog-bias-bench), `CC-BY-4.0`): Paired equal-EV Gain vs. Loss Prospect Theory financial framing tasks.
- **Salesforce AI Research** ([`Salesforce/RealUserSim`](https://huggingface.co/datasets/Salesforce/RealUserSim), `ODC-BY`): Multi-turn real human user utterances across e-commerce and travel/hospitality tasks used strictly for zero-judge external OOD human speech perplexity.
- **Hourcade** (*Child-Computer Interaction*) & **Anthony, Brown, Nias, Tate & Mohan** (CHI / IDC): Empirical child touch-target ergonomics (`60×60 pt` floor, touch scatter, sloppy drag forgiveness) grounding the `v1.2` Age-7 iPad Track.
