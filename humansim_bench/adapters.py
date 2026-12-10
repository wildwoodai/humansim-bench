"""
Standalone Simulator Adapter Layer for HumanSim-Bench.

Supports three backend modes out of the box (zero dependency on CustomerVLM repo):
  1. `dry_run`   — Deterministic zero-GPU mock for instant CI & pipeline testing.
  2. `mlx`       — Local Apple Silicon MLX VLM (`mlx-vlm`), supporting exact
                   masked token-level NLL/Perplexity + optional SITAlign decoding.
  3. `openai`    — Any OpenAI-compatible Vision HTTP API (Ollama, vLLM, LM Studio,
                   OpenAI, Gemini OpenAI-compat endpoint, etc.) using Python stdlib
                   `urllib.request` (zero extra HTTP deps!).
"""

from __future__ import annotations

import base64
import gc
import json
import math
import os
import re
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from .prompts import (
    build_actor_prompt,
    build_anti_assistant_logit_bias,
    select_satisficing_candidate,
)


@dataclass(frozen=True)
class ArmSpec:
    arm_id: str
    label: str
    backend: str  # "mlx" | "openai" | "dry_run"
    model_id: str
    use_sit_align: bool = False
    sit_align_candidates: int = 3
    prompt_style: str = "v4"
    api_base: str | None = None
    api_key_env: str = "OPENAI_API_KEY"


def _check_xml_tags(raw_text: str, prompt_style: str = "v4") -> tuple[bool, bool]:
    if prompt_style in ("v1", "v2"):
        has_think = bool(re.search(r"(?:<think_aloud>|THINK_ALOUD\s*:)", raw_text, re.I))
        has_action = bool(re.search(r"(?:<next_action>\s*\S|NEXT_ACTION\s*:\s*\S)", raw_text, re.I))
        return has_think, has_action
    has_think = bool(re.search(r"<think_aloud>.*?</think_aloud>", raw_text, re.S | re.I))
    has_action = bool(re.search(r"<next_action>\s*\S.*?</next_action>", raw_text, re.S | re.I))
    return has_think, has_action


class SimulatorArm:
    """Self-contained evaluation adapter for MLX, OpenAI-compatible HTTP APIs, or Dry-Run."""

    def __init__(self, spec: ArmSpec, dry_run: bool = False, max_tokens: int = 240, max_image_side: int = 1024) -> None:
        self.spec = spec
        self.dry_run = dry_run or spec.backend == "dry_run"
        self.max_tokens = max_tokens
        self.max_image_side = max_image_side
        self.model: Any = None
        self.processor: Any = None
        self.model_config: Any = None
        self.logit_bias: dict[int, float] = {}
        self.loaded = False
        self.total_generations = 0
        self.total_gen_ms = 0.0

    def ensure_loaded(self) -> None:
        if self.loaded or self.dry_run or self.spec.backend != "mlx":
            return
        import mlx_vlm
        from mlx_vlm.utils import load_config as vlm_load_config
        from .mlx_patches import apply_mlx_vlm_patches

        apply_mlx_vlm_patches()
        self.model, self.processor = mlx_vlm.load(self.spec.model_id)
        self.model_config = vlm_load_config(self.spec.model_id)
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        self.logit_bias = build_anti_assistant_logit_bias(tokenizer)
        self.loaded = True

    def unload(self) -> None:
        self.model = None
        self.processor = None
        self.model_config = None
        self.logit_bias = {}
        self.loaded = False
        gc.collect()
        if self.spec.backend == "mlx":
            try:
                import mlx.core as mx

                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()
            except Exception:
                pass

    def _prepare_image(self, screenshot_path: str | None) -> tuple[str | None, str | None]:
        if not screenshot_path:
            return None, None
        p = Path(screenshot_path)
        if not p.exists():
            raise FileNotFoundError(f"Screenshot not found: {screenshot_path}")
        with Image.open(p) as im:
            w, h = im.size
            if max(w, h) <= self.max_image_side:
                return str(p), None
            scale = self.max_image_side / float(max(w, h))
            resized = im.convert("RGB").resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
            fd, tmp_path = tempfile.mkstemp(prefix="hsb-img-", suffix=".png")
            os.close(fd)
            resized.save(tmp_path, format="PNG")
            return tmp_path, tmp_path

    def _generate_openai_http(
        self,
        prompt_text: str,
        image_path: str | None,
        temperature: float,
        max_tokens: int,
        seed: int | None,
    ) -> str:
        base = (self.spec.api_base or "http://127.0.0.1:11434/v1").rstrip("/")
        url = f"{base}/chat/completions"
        api_key = os.environ.get(self.spec.api_key_env, "")

        content: Any
        if image_path:
            b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
            content = [
                {"type": "text", "text": prompt_text},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ]
        else:
            content = prompt_text

        payload: dict[str, Any] = {
            "model": self.spec.model_id,
            "messages": [{"role": "user", "content": content}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            payload["seed"] = seed

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return str(body["choices"][0]["message"]["content"])

    def _generate_mlx(
        self,
        prompt_text: str,
        image_path: str | None,
        temperature: float,
        max_tokens: int,
        use_logit_bias: bool,
        seed: int | None,
    ) -> str:
        self.ensure_loaded()
        import mlx.core as mx
        import mlx_vlm
        from mlx_vlm.prompt_utils import apply_chat_template

        if seed is not None:
            mx.random.seed(seed)
        num_images = 1 if image_path else 0
        formatted = apply_chat_template(self.processor, self.model_config, prompt_text, num_images=num_images)
        gen_kwargs: dict[str, Any] = {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "repetition_penalty": 1.12,
            "verbose": False,
        }
        if seed is not None:
            gen_kwargs["seed"] = seed
        if use_logit_bias and self.logit_bias:
            gen_kwargs["logit_bias"] = self.logit_bias
        out = mlx_vlm.generate(
            self.model,
            self.processor,
            formatted,
            image=[image_path] if image_path else None,
            **gen_kwargs,
        )
        return out.text if hasattr(out, "text") else str(out)

    def raw_generate(
        self,
        prompt_text: str,
        *,
        image_path: str | None = None,
        temperature: float = 0.5,
        max_tokens: int = 180,
        seed: int | None = None,
    ) -> str:
        if self.dry_run:
            low = prompt_text.lower()
            if "option 1" in low and "option 2" in low:
                return "CHOICE: OPTION 1\nREASON: Option 1 is much clearer and uses plain everyday wording."
            if "q1:" in low and "q10:" in low:
                return "\n".join(f"Q{i}: {2 if i % 2 == 1 else 4}" for i in range(1, 11))
            if "survey" in low:
                return "ANSWER: B — I would get confused by the tech jargon and close the page."
            return "Hmm, I am not sure what this button does. Let me try going back."

        img_for_model, tmp_path = self._prepare_image(image_path)
        try:
            t0 = time.perf_counter()
            self.total_generations += 1
            if self.spec.backend == "openai":
                text = self._generate_openai_http(prompt_text, img_for_model, temperature, max_tokens, seed)
            else:
                text = self._generate_mlx(prompt_text, img_for_model, temperature, max_tokens, self.spec.use_sit_align, seed)
            self.total_gen_ms += (time.perf_counter() - t0) * 1000.0
            return text
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def actor_step(
        self,
        *,
        session_id: str,
        persona_memory: str,
        mission_goal: str,
        screenshot_path: str | None = None,
        turn_prompt: str | None = None,
        comprehension_probe: str | None = None,
        patience_budget: int = 65,
        reading_depth: str = "low",
        history: list[dict[str, str]] | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if self.dry_run:
            return self._dry_run_actor_step(screenshot_path)

        self.ensure_loaded()
        img_for_model, tmp_path = self._prepare_image(screenshot_path)
        try:
            prompt = build_actor_prompt(
                persona_memory=persona_memory,
                mission_goal=mission_goal,
                prompt_style=self.spec.prompt_style,
                patience_budget=patience_budget,
                reading_depth=reading_depth,
                history=history,
                turn_prompt=turn_prompt,
                comprehension_probe=comprehension_probe,
            )
            max_cands = self.spec.sit_align_candidates if self.spec.use_sit_align else 1

            def _gen(idx: int, temp: float) -> str:
                turn_seed = (seed + idx * 17) if seed is not None else None
                self.total_generations += 1
                if self.spec.backend == "openai":
                    return self._generate_openai_http(prompt, img_for_model, temp, self.max_tokens, turn_seed)
                return self._generate_mlx(prompt, img_for_model, temp, self.max_tokens, self.spec.use_sit_align, turn_seed)

            selection = select_satisficing_candidate(
                generator_fn=_gen,
                max_candidates=max_cands,
                patience_budget=patience_budget,
                reading_depth=reading_depth,
                suppressed_tokens_count=len(self.logit_bias),
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.total_gen_ms += elapsed_ms
            has_think, has_action = _check_xml_tags(selection.parsed.raw_text, self.spec.prompt_style)
            return {
                "latent_state": selection.parsed.latent_state,
                "think_aloud": selection.parsed.think_aloud,
                "next_action": selection.parsed.next_action,
                "mental_model": selection.parsed.mental_model,
                "raw_text": selection.parsed.raw_text,
                "has_valid_think_tag": has_think,
                "has_valid_next_action_tag": has_action,
                "candidates_evaluated": selection.candidates_evaluated,
                "selected_score": selection.selected_score,
                "satisficed_early": selection.satisficed_early,
                "latency_ms": round(elapsed_ms, 1),
            }
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def supports_exact_logprobs(self) -> bool:
        return self.dry_run or self.spec.backend == "mlx"

    def score_completion_nll(
        self,
        prefix_messages: list[dict[str, str]],
        target_text: str,
        *,
        apply_logit_bias: bool | None = None,
        max_seq_len: int = 768,
    ) -> dict[str, float]:
        if self.dry_run:
            base = 2.45
            n_tok = max(4, len(target_text.split()))
            return {"nll_sum": round(base * n_tok, 4), "nll_mean": base, "n_tokens": float(n_tok), "ppl": round(math.exp(base), 3)}
        if self.spec.backend != "mlx":
            return {"nll_sum": 0.0, "nll_mean": 0.0, "n_tokens": 0.0, "ppl": 0.0}

        self.ensure_loaded()
        import mlx.core as mx
        import mlx.nn as nn

        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        use_bias = self.spec.use_sit_align if apply_logit_bias is None else apply_logit_bias
        try:
            prefix_str = tokenizer.apply_chat_template(prefix_messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            prefix_str = "\n".join(f"{m['role']}: {m['content']}" for m in prefix_messages) + "\nassistant: "

        prefix_ids = tokenizer.encode(prefix_str, add_special_tokens=False)
        target_ids = tokenizer.encode(target_text, add_special_tokens=False)
        if not target_ids:
            return {"nll_sum": 0.0, "nll_mean": 0.0, "n_tokens": 0.0, "ppl": 1.0}
        if len(target_ids) > max_seq_len - 16:
            target_ids = target_ids[: max_seq_len - 16]
        max_prefix = max(1, max_seq_len - len(target_ids))
        if len(prefix_ids) > max_prefix:
            prefix_ids = prefix_ids[-max_prefix:]

        all_ids = prefix_ids + target_ids
        p_len, tot_len = len(prefix_ids), len(all_ids)
        inp = mx.array([all_ids], dtype=mx.int32)
        lm = getattr(self.model, "language_model", self.model)
        try:
            out = lm(inp, cache=None)
        except TypeError:
            out = lm(inp)
        logits = out.logits[0] if hasattr(out, "logits") else out[0]

        pred_logits = logits[p_len - 1 : tot_len - 1].astype(mx.float32)
        if use_bias and self.logit_bias:
            vocab_sz = int(pred_logits.shape[-1])
            valid_items = [(tid, pen) for tid, pen in self.logit_bias.items() if 0 <= tid < vocab_sz]
            if valid_items:
                tok_ids = mx.array([t for t, _ in valid_items], dtype=mx.int32)
                penalties = mx.array([p for _, p in valid_items], dtype=mx.float32)
                pred_logits = pred_logits.at[:, tok_ids].add(penalties)

        targets = mx.array(all_ids[p_len:tot_len], dtype=mx.int32)
        losses = nn.losses.cross_entropy(pred_logits, targets, reduction="none")
        mx.eval(losses)

        nll_sum = float(mx.sum(losses).item())
        n_tok = len(target_ids)
        nll_mean = nll_sum / max(1, n_tok)
        return {
            "nll_sum": round(nll_sum, 4),
            "nll_mean": round(nll_mean, 4),
            "n_tokens": float(n_tok),
            "ppl": round(math.exp(min(20.0, nll_mean)), 3),
        }

    def score_option_distribution(
        self,
        prefix_messages: list[dict[str, str]],
        options: list[str],
        *,
        apply_logit_bias: bool = False,
        max_seq_len: int = 768,
    ) -> dict[str, float]:
        """Compute exact next-token probability distribution over discrete option labels (A..E)."""
        if self.dry_run or not options:
            u = 1.0 / max(1, len(options))
            return {o: round(u, 4) for o in options}
        if self.spec.backend != "mlx":
            # Remote HTTP API fallback: deterministic choice parse with 0.90 / 0.10 smoothing
            prompt = "\n".join(f"{m['role']}: {m['content']}" for m in prefix_messages)
            txt = self.raw_generate(prompt, temperature=0.0, max_tokens=8).strip().upper()
            picked = next((o for o in options if re.search(rf"\b{re.escape(o)}\b", txt)), options[0])
            base = 0.10 / max(1, len(options))
            return {o: round(base + (0.90 if o == picked else 0.0), 6) for o in options}

        self.ensure_loaded()
        import mlx.core as mx
        import mlx.nn as nn

        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        try:
            prefix_str = tokenizer.apply_chat_template(
                prefix_messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            prefix_str = "\n".join(f"{m['role']}: {m['content']}" for m in prefix_messages) + "\nassistant: "

        prefix_ids = tokenizer.encode(prefix_str, add_special_tokens=False)
        if len(prefix_ids) > max_seq_len:
            prefix_ids = prefix_ids[-max_seq_len:]

        inp = mx.array([prefix_ids], dtype=mx.int32)
        lm = getattr(self.model, "language_model", self.model)
        try:
            out = lm(inp, cache=None)
        except TypeError:
            out = lm(inp)
        logits = out.logits[0] if hasattr(out, "logits") else out[0]
        last_logits = logits[-1].astype(mx.float32)
        if apply_logit_bias and self.logit_bias:
            vocab_sz = int(last_logits.shape[-1])
            valid_items = [(tid, pen) for tid, pen in self.logit_bias.items() if 0 <= tid < vocab_sz]
            if valid_items:
                tok_ids = mx.array([t for t, _ in valid_items], dtype=mx.int32)
                penalties = mx.array([p for _, p in valid_items], dtype=mx.float32)
                last_logits = last_logits.at[tok_ids].add(penalties)

        log_probs = nn.log_softmax(last_logits, axis=-1)
        mx.eval(log_probs)
        vocab_sz = int(log_probs.shape[-1])

        opt_logp: list[float] = []
        for opt in options:
            cand_ids: set[int] = set()
            for variant in (opt, f" {opt}", f"({opt}"):
                ids = tokenizer.encode(variant, add_special_tokens=False)
                if len(ids) == 1 and 0 <= ids[0] < vocab_sz:
                    cand_ids.add(ids[0])
            if not cand_ids:
                ids = tokenizer.encode(opt, add_special_tokens=False)
                if ids and 0 <= ids[0] < vocab_sz:
                    cand_ids.add(ids[0])
            if cand_ids:
                vals = [float(log_probs[tid].item()) for tid in sorted(cand_ids)]
                m = max(vals)
                opt_logp.append(m + math.log(sum(math.exp(v - m) for v in vals)))
            else:
                opt_logp.append(-100.0)

        m_all = max(opt_logp)
        exps = [math.exp(v - m_all) for v in opt_logp]
        denom = sum(exps) or 1.0
        return {o: round(e / denom, 6) for o, e in zip(options, exps)}

    def _dry_run_actor_step(self, screenshot_path: str | None) -> dict[str, Any]:
        img_name = Path(screenshot_path).name if screenshot_path else ""
        if any(k in img_name for k in ("jargon", "defect", "checkout", "search_empty")):
            latent = "confused and impatient, wondering if I clicked the wrong thing"
            if "mobile_clipped" in img_name:
                think = "Wait, that dark bar at the bottom is covering the green confirm button on my phone! I can't tap it."
                action = "Try swiping up once, then close the page"
            elif "silent_save" in img_name:
                think = "Did I miss a box? I clicked Save twice and nothing moved at all."
                action = "Click Save Changes one more time, then give up"
            elif "disabled" in img_name:
                think = "Why is the submit button greyed out? I filled all three boxes already."
                action = "Check the fields again and give up if it stays grey"
            else:
                think = "What is a workspace slug or RBAC manifest? This looks way too complicated for me."
                action = "Hit Back button and leave the page"
        else:
            latent = "relaxed, screen looks clear and straightforward"
            think = "Oh nice, this is super clear and easy to follow."
            action = "Click the main button to finish"
        raw = f"<latent_state>{latent}</latent_state>\n<think_aloud>{think}</think_aloud>\n<next_action>{action}</next_action>"
        return {
            "latent_state": latent,
            "think_aloud": think,
            "next_action": action,
            "mental_model": None,
            "raw_text": raw,
            "has_valid_think_tag": True,
            "has_valid_next_action_tag": True,
            "candidates_evaluated": 1,
            "selected_score": 0.92,
            "satisficed_early": True,
            "latency_ms": 1.0,
        }
