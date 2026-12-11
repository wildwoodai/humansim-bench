"""
Build and publish HumanSim-Bench v1.3 to Hugging Face Datasets Hub (`wildwoodai/humansim-bench`).

Publishes ONLY our 100% original MIT-licensed assets:
  - `data/adult_screens/` (44 pixel-rendered desktop & mobile UI PNGs + metadata.jsonl)
  - `data/kids_screens/`  (17 pixel-rendered Age-7 iPad PNGs + metadata.jsonl)
  - `human_anchor_template.jsonl` (18-person Layer 4 PPI++ anchor template)
  - `results/*.json` (canonical leaderboards incl. External HF Multimodal VLM Showdown)
  - `README.md` (Hugging Face Dataset Card YAML + leaderboards), `LICENSE`, `CREDITS.md`

Upstream v1.3 external datasets (`pitehu/SimBench`, `katsumasay/cog-bias-bench`,
`Salesforce/RealUserSim`) are NEVER redistributed; they are streamed dynamically at eval time.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO_ROOT / "humansim_bench" / "fixtures"
KIDS_FIXTURES_DIR = FIXTURES_DIR / "kids"
RESULTS_DIR = REPO_ROOT / "results"


def _infer_adult_category(stem: str) -> str:
    if stem.startswith("ab_"):
        return "pairwise_ab_order_swapped"
    if stem.startswith("clean_"):
        return "clean_control_neutrality"
    if stem.startswith("cosmetic_"):
        return "cosmetic_invariance"
    if stem.startswith("defect_"):
        return "planted_visual_defect"
    if stem.startswith("ipc_"):
        return "ipc_parametric_leakage_twin"
    if stem.startswith("jargon_") or stem.startswith("plain_"):
        return "plain_vs_jargon_pair"
    if stem.startswith("funnel_"):
        return "multi_step_telemetry_funnel"
    return "adult_ui_probe"


def _infer_kids_category(stem: str) -> str:
    if "clean_" in stem:
        return "clean_neutrality_or_cosmetic"
    if "read_" in stem:
        return "reading_ceiling_simple_vs_jargon"
    if "mistake_" in stem:
        return "warm_hint_vs_harsh_red_x"
    if "touch_" in stem:
        return "touch_target_60pt_vs_28pt"
    if "gate_" in stem:
        return "parental_gate_or_paywall"
    if "stretch_" in stem:
        return "stretch_math_cognitive_humility"
    return "kids_ipad_probe"


def _build_hf_readme(repo_readme_text: str) -> str:
    yaml_header = """---
license: mit
pretty_name: HumanSim-Bench v1.3
language:
  - en
task_categories:
  - image-text-to-text
  - visual-question-answering
tags:
  - human-simulation
  - user-simulation
  - ux-benchmark
  - multimodal
  - vlm
  - kids-hci
  - behavioral-economics
  - zero-circular-judge
  - mlx
configs:
  - config_name: adult_screens
    data_files:
      - split: test
        path: data/adult_screens/**
  - config_name: kids_screens
    data_files:
      - split: test
        path: data/kids_screens/**
---

"""
    return yaml_header + repo_readme_text


def export_and_push(repo_id: str, *, push: bool = True, private: bool = False) -> None:
    with tempfile.TemporaryDirectory(prefix="humansim_bench_hf_") as tmp:
        stage = Path(tmp)
        adult_out = stage / "data" / "adult_screens"
        kids_out = stage / "data" / "kids_screens"
        res_out = stage / "results"
        adult_out.mkdir(parents=True, exist_ok=True)
        kids_out.mkdir(parents=True, exist_ok=True)
        res_out.mkdir(parents=True, exist_ok=True)

        # 1. Adult Web/Mobile 44 pixel screens + metadata.jsonl
        adult_meta = []
        for png in sorted(FIXTURES_DIR.glob("*.png")):
            shutil.copy2(png, adult_out / png.name)
            with Image.open(png) as im:
                w, h = im.size
            adult_meta.append({
                "file_name": png.name,
                "screen_id": png.stem,
                "track": "adult",
                "category": _infer_adult_category(png.stem),
                "width": w,
                "height": h,
                "license": "MIT",
            })
        with (adult_out / "metadata.jsonl").open("w", encoding="utf-8") as f:
            for row in adult_meta:
                f.write(json.dumps(row) + "\n")

        # 2. Child / Age-7 iPad 17 pixel screens + metadata.jsonl
        kids_meta = []
        for png in sorted(KIDS_FIXTURES_DIR.glob("*.png")):
            shutil.copy2(png, kids_out / png.name)
            with Image.open(png) as im:
                w, h = im.size
            kids_meta.append({
                "file_name": png.name,
                "screen_id": png.stem,
                "track": "kids",
                "category": _infer_kids_category(png.stem),
                "width": w,
                "height": h,
                "license": "MIT",
            })
        with (kids_out / "metadata.jsonl").open("w", encoding="utf-8") as f:
            for row in kids_meta:
                f.write(json.dumps(row) + "\n")

        # 3. Human anchor template, results JSONs, docs/charts/*.png, LICENSE, CREDITS, HF Dataset Card README
        shutil.copy2(REPO_ROOT / "humansim_bench" / "human_anchor_template.jsonl", stage / "human_anchor_template.jsonl")
        shutil.copy2(REPO_ROOT / "LICENSE", stage / "LICENSE")
        shutil.copy2(REPO_ROOT / "CREDITS.md", stage / "CREDITS.md")
        for jf in sorted(RESULTS_DIR.glob("*.json")):
            shutil.copy2(jf, res_out / jf.name)

        charts_src = REPO_ROOT / "docs" / "charts"
        if charts_src.exists():
            charts_out = stage / "docs" / "charts"
            charts_out.mkdir(parents=True, exist_ok=True)
            for cpng in sorted(charts_src.glob("*.png")):
                shutil.copy2(cpng, charts_out / cpng.name)

        readme_src = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        (stage / "README.md").write_text(_build_hf_readme(readme_src), encoding="utf-8")

        print(
            f"Staged HumanSim-Bench v1.3 HF package: "
            f"{len(adult_meta)} adult screens, {len(kids_meta)} kids screens, "
            f"{len(list(res_out.glob('*.json')))} result JSONs."
        )

        if not push:
            print("Dry export only (--no-push).")
            return

        api = HfApi()
        api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
        commit = api.upload_folder(
            folder_path=str(stage),
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="Publish HumanSim-Bench v1.3 (Adult 44-screen + Kids Age-7 17-screen + External HF VLM Showdown)",
        )
        print(f"Published to Hugging Face: https://huggingface.co/datasets/{repo_id}")
        print(f"Commit info: {commit}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and push HumanSim-Bench v1.3 to Hugging Face Datasets Hub")
    parser.add_argument("--repo-id", default="wildwoodai/humansim-bench")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--no-push", action="store_true")
    args = parser.parse_args()
    export_and_push(args.repo_id, push=not args.no_push, private=args.private)


if __name__ == "__main__":
    main()
