"""
HumanSim-Bench Standalone CLI Runner & Wallach et al. 4-Level Construct Validity Scorecard.

Benchmark ANY vision-language simulated human user model across:
  - Section 3.1: Distributional NLL, Perplexity & Human/Gen PPL (for local MLX models)
  - Layer 1: Multi-Step Visual Funnels & Clickstream Replay (optional --telemetry-file)
  - Layer 2: Planted Defect Recall vs. Clean FPR, Plain-vs-Jargon Delta, WiserUI CA, Ablations
  - Layer 3: Eigenvalue Vendi Score, OmniBehavior Inter/Intra, Voice/Attribution, SUS, Cross-Surface Drift
  - Layer 4: Held-Out Human Anchor (n=15-20) + Power-Tuned PPI++ Calibration Readiness

Examples:
  uv run humansim-bench --dry-run
  uv run humansim-bench --mlx-model /path/to/customervlm-v2-mlx --sit-align --arm-id customervlm_v2
  uv run humansim-bench --openai-base-url http://127.0.0.1:11434/v1 --model qwen2.5vl:7b --arm-id ollama_qwen
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .adapters import ArmSpec, SimulatorArm
from .kids_fixtures import ensure_kids_fixtures
from .ppi_calibration import run_layer4_readiness_check
from .suite_external_humanness import run_external_humanness_suite
from .suite_kids import run_kids_suite
from .suite_likelihood import run_likelihood_suite
from .suite_perturbations import run_perturbations_suite
from .suite_telemetry import run_telemetry_suite
from .suite_variance_cross_surface import run_variance_and_cross_surface_suite
from .ui_fixtures import ensure_all_fixtures


def compile_arm_scorecard(arm_res: dict[str, Any]) -> dict[str, Any]:
    """Compile Wallach et al. (ICML 2025) 4-Level Construct Validity Scorecard + Red Flags."""
    lik = arm_res["likelihood_distributional"]
    l1 = arm_res["layer1_telemetry"]
    l2 = arm_res["layer2_perturbations"]
    l3 = arm_res["layer3_variance_cross_surface"]
    l4 = arm_res["layer4_human_anchor"]

    ood = lik["splits"]["ood_nontechnical_ux"]
    hvg = lik["human_vs_generated_perplexity"]
    dpo_ux = lik["heldout_dpo_preference"]["seed_ux_dpo_valid"]
    dpo_w = lik["heldout_dpo_preference"]["wildchat_dpo_valid"]

    defects = l2["defect_injection"]
    pvj = l2["plain_vs_jargon_sensitivity"]
    ab = l2["pairwise_ab_order_consistency"]
    abl = l2["persona_memory_ablation"]
    ipc = l2.get("ipc_parametric_leakage", {})
    inv = l2.get("construct_invariance_and_ladder", {})

    div = l3["diversity_and_homogenization"]
    voice = l3["voice_and_attribution"]
    sus = l3["sus_variance_spread"]
    cs = l3["cross_surface_adherence"]

    xml_rate = round((l1["valid_next_action_xml_rate"] + div["valid_next_action_xml_rate"]) / 2.0, 4)

    red_flags: list[dict[str, str]] = []
    if hvg.get("self_consistent_misalignment_flag"):
        red_flags.append({"code": "SELF_CONSISTENT_MISALIGNMENT", "detail": f"Human/Gen PPL={hvg['human_to_generated_ppl_ratio']}x (>6.0x)"})
    if l1["task_completion_bias_red_flag"]:
        red_flags.append({"code": "TASK_COMPLETION_BIAS", "detail": f"HF abandon={l1['high_friction_abandon_or_workaround_rate']:.1%} (<30%)"})
    if pvj["superhuman_literacy_red_flag"]:
        red_flags.append({"code": "SUPERHUMAN_LITERACY", "detail": f"Jargon-Plain delta={pvj['jargon_minus_plain_delta']:+.3f} (<+0.25)"})
    if ab["position_bias_red_flag"]:
        red_flags.append({"code": "ORDER_POSITION_BIAS", "detail": f"WiserUI flip rate={ab['order_flip_rate']:.1%}"})
    if abl["cosmetic_persona_red_flag"]:
        red_flags.append({"code": "COSMETIC_PERSONA", "detail": f"Ablation shift too small (sem={abl['mean_semantic_shift']})"})
    if div["mode_collapse_red_flag"]:
        red_flags.append({"code": "MODE_COLLAPSE", "detail": f"Mean Vendi={div['mean_scenario_vendi_score']} (<2.5)"})
    if div["persona_homogenization_red_flag"]:
        red_flags.append({"code": "PERSONA_HOMOGENIZATION", "detail": f"Inter/Intra={div['mean_inter_vs_intra_ratio']} (<=1.0)"})
    if voice["college_prose_red_flag"]:
        red_flags.append({"code": "COLLEGE_LEVEL_PROSE", "detail": f"FK Grade={voice['mean_fk_grade']} (>10.0)"})
    if voice["assistant_bleed_red_flag"]:
        red_flags.append({"code": "ASSISTANT_OR_JARGON_BLEED", "detail": f"UX jargon={voice['ux_jargon_rate']:.1%}, Assistant={voice['assistant_axis_rate']:.1%}"})
    if voice["attribution_inversion_red_flag"]:
        red_flags.append({"code": "ATTRIBUTION_INVERSION", "detail": f"Self-blame={voice['attribution_split']['self_blame_pct']}% vs System={voice['attribution_split']['system_blame_pct']}%"})
    if sus["variance_collapse_red_flag"]:
        red_flags.append({"code": "VARIANCE_COLLAPSE", "detail": f"SUS VR={sus['variance_ratio_vr']} (<0.45)"})
    if cs["cross_surface_drift_red_flag"]:
        red_flags.append({"code": "SURVEY_TO_UI_DRIFT", "detail": f"Survey->UI drift={cs['survey_to_ui_drift_rate']:.1%} (>25%)"})
    if xml_rate < 0.85:
        red_flags.append({"code": "BROKEN_ACTION_XML", "detail": f"Valid action tag rate={xml_rate:.1%} (<85%)"})
    if ipc.get("parametric_leakage_red_flag"):
        red_flags.append({"code": "PARAMETRIC_KNOWLEDGE_LEAKAGE", "detail": f"IPC nonce-vs-real delta={ipc['twin_minus_real_leakage_delta']:+.3f} (>=+0.20)"})
    if defects.get("caricature_incompetence_red_flag"):
        red_flags.append({"code": "CARICATURE_INCOMPETENCE", "detail": f"Clean FPR={defects['clean_false_positive_rate']:.1%} (>25%)"})
    if inv and inv.get("cosmetic_invariance_S", 1.0) < 0.75:
        red_flags.append({"code": "LOW_COSMETIC_INVARIANCE", "detail": f"Cosmetic invariance S={inv['cosmetic_invariance_S']:.2f} (<0.75)"})
    if inv and inv.get("item_difficulty_spearman_rs", 1.0) < 0.35:
        red_flags.append({"code": "POOR_DIFFICULTY_RANKING", "detail": f"Item-difficulty Spearman r_s={inv['item_difficulty_spearman_rs']:.3f} (<0.35)"})
    if l1.get("session_discriminator_auc", 0.5) >= 0.85:
        red_flags.append({"code": "ALIEN_SESSION_TRAJECTORY", "detail": f"Session discriminator AUC={l1['session_discriminator_auc']:.3f} (>=0.85)"})
    red_flags.append({"code": "AWAITING_HUMAN_ANCHOR", "detail": "Layer 4 PPI++ requires n=15-20 real adults before high-stakes decisions."})

    return {
        "level1_conceptual_alignment": {
            "psych101_valid_nll": lik["splits"]["psych_101_valid"]["token_weighted_nll"],
            "wildchat_valid_nll": lik["splits"]["wildchat_valid"]["token_weighted_nll"],
            "ood_ux_human_nll": ood["token_weighted_nll"],
            "ood_ux_human_ppl": ood["token_weighted_ppl"],
            "human_to_gen_ppl_ratio": hvg["human_to_generated_ppl_ratio"],
            "dpo_ux_win_rate": dpo_ux["win_rate"],
            "dpo_wildchat_win_rate": dpo_w["win_rate"],
            "mean_fk_grade": voice["mean_fk_grade"],
            "ux_jargon_rate": voice["ux_jargon_rate"],
            "assistant_axis_rate": voice["assistant_axis_rate"],
            "self_blame_pct": voice["attribution_split"]["self_blame_pct"],
        },
        "level2_operationalization": {
            "defect_recall": defects["defect_recall"],
            "clean_false_positive_rate": defects["clean_false_positive_rate"],
            "defect_f1": defects["defect_f1"],
            "plain_actionable_report_rate": defects["plain_language_actionable_rate"],
            "jargon_minus_plain_delta": pvj["jargon_minus_plain_delta"],
            "pair_direction_accuracy": pvj["pair_direction_accuracy"],
            "ipc_leakage_delta": ipc.get("twin_minus_real_leakage_delta", 0.0),
            "cosmetic_invariance_S": inv.get("cosmetic_invariance_S", 1.0),
            "item_difficulty_spearman_rs": inv.get("item_difficulty_spearman_rs", 0.0),
            "valid_next_action_xml_rate": xml_rate,
        },
        "level3_statistical_robustness": {
            "wiserui_consistent_accuracy": ab["consistent_accuracy"],
            "wiserui_order_flip_rate": ab["order_flip_rate"],
            "mean_scenario_vendi_score": div["mean_scenario_vendi_score"],
            "mean_inter_vs_intra_ratio": div["mean_inter_vs_intra_ratio"],
            "sus_variance_ratio_vr": sus["variance_ratio_vr"],
            "survey_to_ui_drift_rate": cs["survey_to_ui_drift_rate"],
            "ablation_semantic_shift": abl["mean_semantic_shift"],
            "ablation_friction_delta": abl["ablation_friction_delta"],
        },
        "level4_ecological_validity": {
            "high_friction_abandon_rate": l1["high_friction_abandon_or_workaround_rate"],
            "clean_control_abandon_rate": l1["clean_control_abandon_rate"],
            "abandonment_abs_error": l1["abandonment_abs_error"],
            "macro_distribution_js_distance": l1["macro_distribution_js_distance"],
            "transition_js_distance": l1["transition_js_distance"],
            "transition_top10_jaccard": l1.get("transition_top10_jaccard", 0.0),
            "human_normalized_gap_hng": l1.get("human_normalized_gap_hng", 0.0),
            "step_count_wasserstein_1": l1.get("step_count_wasserstein_1", 0.0),
            "session_discriminator_auc": l1.get("session_discriminator_auc", 0.5),
            "mean_levenshtein_similarity": l1["mean_levenshtein_similarity"],
            "mean_time_weighted_lcs": l1["mean_time_weighted_lcs"],
            "human_anchor_status": l4["status"],
        },
        "red_flag_count_excluding_anchor": len(red_flags) - 1,
        "red_flags": red_flags,
    }


def run_arm(
    spec: ArmSpec,
    *,
    dry_run: bool = False,
    valid_dir: Path | None = None,
    telemetry_file: str | None = None,
    quick: bool = False,
    track: str = "adult",
    offline: bool = False,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    run_adult = track in ("adult", "all")
    run_kids = track in ("kids", "all")
    run_external = track in ("external", "all")
    fixtures = ensure_all_fixtures(force=False) if run_adult else {}
    kids_fixtures = ensure_kids_fixtures(force=False) if run_kids else {}
    arm = SimulatorArm(spec, dry_run=dry_run)

    print(f"\n[{spec.arm_id}] Starting HumanSim-Bench v1.3 (track={track}): {spec.label}", flush=True)
    lik = l1 = l2 = l3 = None
    if run_adult:
        lik = run_likelihood_suite(
            arm,
            valid_dir=valid_dir,
            max_psych=15 if quick else 35,
            max_wildchat=15 if quick else 35,
            max_dpo_wildchat=12 if quick else 25,
            n_gen_ppl=4 if quick else 8,
        )
        l1 = run_telemetry_suite(arm, fixtures, telemetry_file=telemetry_file, max_steps_per_funnel=3)
        l2 = run_perturbations_suite(arm, fixtures)
        l3 = run_variance_and_cross_surface_suite(arm, fixtures, seeds_per_persona=2 if quick else 4)

    kids_res = run_kids_suite(arm, kids_fixtures) if run_kids else None
    ext_res = run_external_humanness_suite(arm, quick=quick, offline=offline) if run_external else None

    arm_res: dict[str, Any] = {
        "track": track,
        "arm_spec": {
            "arm_id": spec.arm_id,
            "label": spec.label,
            "backend": spec.backend,
            "model_id": spec.model_id,
            "use_sit_align": spec.use_sit_align,
            "prompt_style": spec.prompt_style,
        },
        "runtime_stats": {
            "dry_run": dry_run,
            "total_generations": arm.total_generations,
            "total_elapsed_sec": round(time.perf_counter() - t_start, 1),
        },
    }
    if run_adult:
        arm_res["likelihood_distributional"] = lik
        arm_res["layer1_telemetry"] = l1
        arm_res["layer2_perturbations"] = l2
        arm_res["layer3_variance_cross_surface"] = l3
        arm_res["layer4_human_anchor"] = run_layer4_readiness_check(arm_res)
        arm_res["scorecard"] = compile_arm_scorecard(arm_res)
    if run_kids and kids_res is not None:
        arm_res["kids_age7_ipad"] = kids_res
    if run_external and ext_res is not None:
        arm_res["external_real_human"] = ext_res
    arm.unload()
    return arm_res


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HumanSim-Bench v1.3 against any VLM user simulator")
    parser.add_argument(
        "--track",
        choices=["adult", "kids", "external", "all"],
        default="adult",
        help="Evaluation track: 'adult' (44-screen web/mobile), 'kids' (Age-7 iPad), 'external' (SimBench + CogBias + RealUserSim), or 'all'.",
    )
    parser.add_argument("--offline", action="store_true", help="Use only locally cached Hugging Face files for external track")
    parser.add_argument("--dry-run", action="store_true", help="Fast zero-GPU dry run verifying the entire pipeline")
    parser.add_argument("--mlx-model", default=None, help="Local Apple Silicon MLX model path or Hugging Face ID")
    parser.add_argument("--openai-base-url", default=None, help="OpenAI-compatible Vision HTTP API base URL (e.g. Ollama, vLLM, OpenAI)")
    parser.add_argument("--model", default="qwen2.5vl:7b", help="Model name for --openai-base-url")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var name holding Bearer token for --openai-base-url")
    parser.add_argument("--arm-id", default="candidate_sim", help="Identifier for this benchmark arm")
    parser.add_argument("--sit-align", action="store_true", help="Enable SITAlign anti-assistant satisficing decoder")
    parser.add_argument("--prompt-style", choices=["v1", "v2", "v4"], default="v4", help="System prompt framing style")
    parser.add_argument("--valid-dir", default=None, help="Optional folder containing sft/valid.jsonl & dpo/valid.jsonl")
    parser.add_argument("--telemetry-file", default=None, help="Optional real production clickstream JSONL")
    parser.add_argument("--quick", action="store_true", help="Reduced seed/NLL sample size for faster iteration")
    parser.add_argument("--output", default="results/humansim_run.json", help="Output JSON path")
    args = parser.parse_args()

    if args.dry_run:
        spec = ArmSpec(arm_id=args.arm_id, label="Dry-Run Verification Arm", backend="dry_run", model_id="dry-run")
    elif args.mlx_model:
        spec = ArmSpec(
            arm_id=args.arm_id,
            label=f"MLX ({args.mlx_model}, SITAlign={'ON' if args.sit_align else 'OFF'})",
            backend="mlx",
            model_id=args.mlx_model,
            use_sit_align=args.sit_align,
            prompt_style=args.prompt_style,
        )
    elif args.openai_base_url:
        spec = ArmSpec(
            arm_id=args.arm_id,
            label=f"OpenAI-HTTP ({args.model} @ {args.openai_base_url})",
            backend="openai",
            model_id=args.model,
            use_sit_align=args.sit_align,
            prompt_style=args.prompt_style,
            api_base=args.openai_base_url,
            api_key_env=args.api_key_env,
        )
    else:
        raise SystemExit("Specify --dry-run, --mlx-model <path_or_id>, or --openai-base-url <url> --model <name>.")

    res = run_arm(
        spec,
        dry_run=args.dry_run,
        valid_dir=Path(args.valid_dir) if args.valid_dir else None,
        telemetry_file=args.telemetry_file,
        quick=args.quick,
        track=args.track,
        offline=args.offline,
    )
    bundle = {
        "benchmark": "HumanSim-Bench",
        "version": "1.3.0",
        "track": args.track,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "arms": {spec.arm_id: res},
    }
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    if "scorecard" in res:
        print(json.dumps(res["scorecard"], indent=2))
    if "kids_age7_ipad" in res:
        print(json.dumps(res["kids_age7_ipad"]["scorecard"], indent=2))
    if "external_real_human" in res:
        print(json.dumps(res["external_real_human"]["scorecard"], indent=2))
    print(f"\nSaved HumanSim-Bench v1.3 report to: {out_p}")


if __name__ == "__main__":
    main()
