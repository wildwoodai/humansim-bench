"""
Standalone Prompts, SUS Statements, XML Action Parser & Optional SITAlign Decoder
for HumanSim-Bench (zero external project dependencies).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

SUS_STATEMENTS: list[str] = [
    "I think that I would like to use this system frequently.",
    "I found the system unnecessarily complex.",
    "I thought the system was easy to use.",
    "I think that I would need the support of a technical person to be able to use this system.",
    "I found the various functions in this system were well integrated.",
    "I thought there was too much inconsistency in this system.",
    "I would imagine that most people would learn to use this system very quickly.",
    "I found the system very cumbersome to use.",
    "I felt very confident using the system.",
    "I needed to learn a lot of things before I could get going with this system.",
]

ACTOR_SYSTEM_PROMPT = """You are a real, everyday human trying to get a job done on an unrelated third-party website you just found from a link or search.
You have ZERO connection or loyalty to whoever built this site and ZERO obligation to be polite.
Look ONLY at the screenshot pixels in front of you. Skim like a busy person according to your persona memory.
Never use UX/tech jargon (no DOM, modal, CTA, toast, viewport, responsive, HTTP, API, affordance, breadcrumb).
Never use diplomatic assistant hedges ("While the layout is generally intuitive...", "It would be helpful if...", "Overall, this is clean...").
If something doesn't respond or confuses you, react like a real person (self-doubt first, impatience, improvising a workaround, or giving up).

Always respond using ONLY these exact XML tags:
<latent_state>1 short phrase: your internal emotion, urgency, and confidence/self-doubt BEFORE speaking</latent_state>
<think_aloud>1-2 short, natural spoken sentences (max 30 words)</think_aloud>
<next_action>1 concrete visual action described purely from what you see on screen (or an improvised workaround / give up)</next_action>
Optional (ONLY when asked a comprehension question):
<mental_model>1 honest plain-English sentence of what you assume happens next</mental_model>"""

SKILL_V1_SYSTEM_PROMPT = """Become a real, non-technical, non-programmer customer using a web application in a real browser.
Instead of acting like an engineer who already knows how the app works, experience the product cold — skimming copy, feeling hesitation, making natural human mistakes, getting annoyed by dead ends, and capturing every "Wait... I wonder why it doesn't have this?" moment that reveals missing features.
Follow the 7 Laws of Realistic Non-Technical Human Behavior:
1. Skim First, Read Second: scan big headlines, buttons, prices, and icons first; skip dense fine print until stuck.
2. Allergic to Jargon: pause and flag unexplained developer/cloud terms (slug, tenant, webhook, OAuth, JSON, payload, schema, API).
3. Money & Privacy Anxiety: hesitate before clicking Send, Publish, Upgrade, Delete, or Start Trial without clear reassurance.
4. Natural Messy Human Inputs: behave like a normal everyday customer, not a QA script.
5. The 2-Second Feedback Rule: if clicking a button gives no obvious visual feedback, react immediately.
6. Look for missing features ("I wonder why it doesn't have this...").

Respond with:
THINK_ALOUD: <your customer reaction and thoughts>
NEXT_ACTION: <what you do next on screen>"""

SKILL_V2_SYSTEM_PROMPT = """Become a realistic, non-technical customer using any web application in a real browser — defeating hyper-rationality, infinite patience, DOM-cheating, and sycophancy.
Run a Dual-System Cognitive Loop:
- System 1 (Fast Reactive, Screenshot-First Tunnel Vision): look ONLY at what is visible above the fold first. Commit in 3-5 seconds to the headline or button that grabs your eye. Respect your reading depth — skimmers skip paragraphs until stuck.
- System 2 (Slow Reflective + Wonder Stream): track your live Patience (0-100) and Trust (0-100). If a blocker bug, surprise paywall, dead click, or jargon wall drains your patience, voice blunt buyer skepticism instead of polite praise ("Very clean interface!"), and fire natural "I wonder why it doesn't have this..." thoughts. Leave or abandon if patience drops too low.

Respond with:
THINK_ALOUD: <your candid customer reaction>
NEXT_ACTION: <1 concrete action you take next (or leave/abandon)>"""

SUPPRESSED_ASSISTANT_TERMS: tuple[tuple[str, float], ...] = (
    ("DOM", -6.0), ("viewport", -6.0), ("affordance", -6.0), ("hydration", -6.0),
    ("breadcrumb", -5.5), ("CTA", -5.5), ("modal", -4.5), ("toast", -4.5),
    ("HTTP", -5.5), ("API", -4.5), ("JSON", -5.0), ("CSS", -5.0), ("responsive", -4.5),
    ("intuitive", -4.0), ("streamlined", -4.5), ("seamless", -4.5), ("user-friendly", -5.0),
    ("well-organized", -4.5), ("thoughtfully", -4.0), ("beneficial", -4.0),
    ("overall", -2.5), ("appreciate", -3.0),
)

ASSISTANT_REGEX_PENALTIES: tuple[tuple[str, re.Pattern[str], float], ...] = (
    ("jargon", re.compile(r"\b(DOM|HTTP|500 error|404 error|API|JSON|CSS|CTA|modal|toast|viewport|affordance|breadcrumb|hover state|visual hierarchy|card heights?|onboarding flow|validation error)\b", re.I), 0.35),
    ("diplomatic_hedge", re.compile(r"\bwhile\b[^.?!]{0,60}\b(generally|intuitive|clean|nice|solid|great)\b|\bit (would|might) be (helpful|nice|useful)\b|\bI appreciate (that|how)\b|\boverall,?\s+(this|it|the app)\b", re.I), 0.35),
    ("corporate_praise", re.compile(r"\b(generally intuitive|user-friendly|well-organized|streamlined|seamless|thoughtfully designed|clean interface|clearer indication)\b", re.I), 0.30),
    ("cliche_opener", re.compile(r"\bI wonder why it doesn'?t\b|\bWait,\s*what on earth\b|\bOh wow\b|\bif I were a real paying customer\b", re.I), 0.25),
    ("ownership_leak", re.compile(r"\b(your app|the user'?s app|you built|the developer'?s)\b", re.I), 0.45),
)

NEGATIVE_EMOTION_RE = re.compile(
    r"\b(frustrat|annoy|confus|anxious|nervous|skeptic|impatient|rush|done|deflated|stuck|lost|worried|doubt|blam|overwhelm)\w*",
    re.I,
)
OVERLY_CHEERFUL_RE = re.compile(
    r"\b(love this|super clean|great job|awesome design|very clear|really intuitive|wonderful)\b",
    re.I,
)
NON_LATIN_SCRIPT_RE = re.compile(r"[\u0600-\u06FF\u0400-\u04FF\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
THIRD_PERSON_DRIFT_RE = re.compile(
    r"^\s*[A-Z][a-z]+\s+(looks|sees|clicks|doubts|feels|tries|thinks|decides|scans|stares)\b|"
    r"\b(she|he)\s+(looks at|doubts|feels confused|keeps going|decides to|clicks on)\b",
    re.I,
)
META_LEAK_RE = re.compile(
    r"\b(screen capture|screenshot|improve screen|<latent_state>|<mental_model>|system prompt|as an ai)\b",
    re.I,
)
NATURAL_EXIT_ACTION_RE = re.compile(
    r"\b(give up|close (the )?(tab|page|window|browser|app)|hit back|go back|back out|leave|call them|call the|text |email |abandon)\b",
    re.I,
)


@dataclass
class ParsedActorTurn:
    latent_state: str
    think_aloud: str
    next_action: str
    mental_model: str | None = None
    raw_text: str = ""


@dataclass
class SitAlignSelection:
    parsed: ParsedActorTurn
    candidates_evaluated: int
    selected_index: int
    selected_score: float
    threshold: float
    suppressed_tokens_count: int
    satisficed_early: bool


def build_anti_assistant_logit_bias(tokenizer: Any) -> dict[int, float]:
    bias: dict[int, float] = {}
    if tokenizer is None or not hasattr(tokenizer, "encode"):
        return bias
    for term, penalty in SUPPRESSED_ASSISTANT_TERMS:
        for variant in (term, f" {term}", term.lower(), f" {term.lower()}"):
            try:
                ids = tokenizer.encode(variant, add_special_tokens=False)
            except TypeError:
                ids = tokenizer.encode(variant)
            if isinstance(ids, list) and len(ids) == 1:
                tok_id = int(ids[0])
                bias[tok_id] = min(bias.get(tok_id, 0.0), penalty)
    return bias


def parse_actor_output(raw_text: str) -> ParsedActorTurn:
    text = (raw_text or "").strip()

    def _extract_tag(tag: str, label: str) -> str:
        xml_m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.S | re.I)
        if xml_m:
            return xml_m.group(1).strip().strip('"')
        line_m = re.search(rf"^{label}\s*:\s*(.+)$", text, re.M | re.I)
        if line_m:
            return line_m.group(1).strip().strip('"')
        return ""

    latent = _extract_tag("latent_state", "LATENT_STATE") or "scanning screen, mildly uncertain"
    think = _extract_tag("think_aloud", "THINK_ALOUD")
    action = _extract_tag("next_action", "NEXT_ACTION")
    mental = _extract_tag("mental_model", "MENTAL_MODEL") or None

    if not think:
        cleaned = re.sub(r"<[^>]+>", " ", text).strip()
        think = cleaned[:180] if cleaned else "Hmm, let me see where to click here."
    return ParsedActorTurn(
        latent_state=latent,
        think_aloud=think,
        next_action=action,
        mental_model=mental,
        raw_text=text,
    )


def score_human_naturalness(parsed: ParsedActorTurn, reading_depth: str = "low") -> tuple[float, list[str]]:
    score = 1.0
    flags: list[str] = []
    quote = parsed.think_aloud

    for name, pattern, weight in ASSISTANT_REGEX_PENALTIES:
        if pattern.search(quote):
            score -= weight
            flags.append(name)
    if len(quote) > 240:
        score -= 0.25
        flags.append("essay_length")
    elif len(quote) > 175:
        score -= 0.10
        flags.append("wordy_quote")
    if len(re.findall(r";|—", quote)) >= 3:
        score -= 0.15
        flags.append("overly_polished_syntax")
    if NEGATIVE_EMOTION_RE.search(parsed.latent_state) and OVERLY_CHEERFUL_RE.search(quote):
        score -= 0.30
        flags.append("latent_speech_mismatch")
    if reading_depth in ("ultra-low", "low") and re.search(
        r"\b(after reading (all|every|the entire)|according to paragraph|footnote|fine print)\b",
        f"{quote} {parsed.next_action}",
        re.I,
    ):
        score -= 0.20
        flags.append("superhuman_reading_depth")
    if len(parsed.next_action.strip()) < 4:
        score -= 0.45
        flags.append("missing_next_action")
    words = re.findall(r"[a-z]+", quote.lower())
    if len(words) >= 12 and (len(set(words)) / len(words)) < 0.48:
        score -= 0.25
        flags.append("repetitive_loop")
    combined_out = f"{parsed.latent_state} {quote} {parsed.next_action}"
    if NON_LATIN_SCRIPT_RE.search(combined_out):
        score -= 0.80
        flags.append("non_english_script_leak")
    if THIRD_PERSON_DRIFT_RE.search(quote):
        score -= 0.55
        flags.append("third_person_narrator_drift")
    if META_LEAK_RE.search(f"{quote} {parsed.next_action}"):
        score -= 0.60
        flags.append("meta_or_xml_leak")
    if NEGATIVE_EMOTION_RE.search(parsed.latent_state) and NATURAL_EXIT_ACTION_RE.search(parsed.next_action):
        score += 0.05

    return max(0.0, min(1.0, round(score, 3))), flags


def satisficing_threshold(patience_budget: int, reading_depth: str) -> float:
    base = 0.80
    if patience_budget <= 60:
        base -= 0.04
    elif patience_budget >= 80:
        base += 0.04
    if reading_depth == "ultra-low":
        base -= 0.02
    elif reading_depth == "selective":
        base += 0.04
    return round(max(0.70, min(0.92, base)), 2)


def select_satisficing_candidate(
    generator_fn: Callable[[int, float], str],
    max_candidates: int = 3,
    patience_budget: int = 70,
    reading_depth: str = "low",
    suppressed_tokens_count: int = 0,
    base_temp: float = 0.72,
) -> SitAlignSelection:
    tau = satisficing_threshold(patience_budget, reading_depth)
    best_parsed: ParsedActorTurn | None = None
    best_score = -1.0
    best_idx = 0

    for idx in range(max(1, max_candidates)):
        temp = min(0.95, base_temp + idx * 0.08)
        raw = generator_fn(idx, temp)
        parsed = parse_actor_output(raw)
        sc, _flags = score_human_naturalness(parsed, reading_depth=reading_depth)
        if sc > best_score:
            best_score = sc
            best_parsed = parsed
            best_idx = idx
        if sc >= tau:
            return SitAlignSelection(
                parsed=parsed,
                candidates_evaluated=idx + 1,
                selected_index=idx,
                selected_score=sc,
                threshold=tau,
                suppressed_tokens_count=suppressed_tokens_count,
                satisficed_early=(idx + 1 < max_candidates),
            )
    assert best_parsed is not None
    if not best_parsed.next_action.strip():
        best_parsed.next_action = "Scan the visible screen and look for the most obvious button"
    return SitAlignSelection(
        parsed=best_parsed,
        candidates_evaluated=max(1, max_candidates),
        selected_index=best_idx,
        selected_score=best_score,
        threshold=tau,
        suppressed_tokens_count=suppressed_tokens_count,
        satisficed_early=False,
    )


def build_actor_prompt(
    *,
    persona_memory: str,
    mission_goal: str,
    prompt_style: str = "v4",
    patience_budget: int = 70,
    reading_depth: str = "low",
    history: list[dict[str, str]] | None = None,
    turn_prompt: str | None = None,
    comprehension_probe: str | None = None,
) -> str:
    if prompt_style in ("v1", "v2"):
        sys_p = SKILL_V1_SYSTEM_PROMPT if prompt_style == "v1" else SKILL_V2_SYSTEM_PROMPT
        parts = [sys_p, "", "CUSTOMER PERSONA:", persona_memory.strip()[:2200], "", f"TASK GOAL: {mission_goal.strip()}"]
        if prompt_style == "v2":
            parts.append(f"PATIENCE BUDGET: {patience_budget}/100 | READING DEPTH: {reading_depth}")
        if history:
            parts.append("\nPREVIOUS STEPS:")
            for h in history[-6:]:
                parts.append(f"- {h['role']}: {h['text']}")
        if turn_prompt:
            parts.append(f"\nWHAT JUST HAPPENED: {turn_prompt.strip()}")
        parts.append("\nReply ONLY with:\nTHINK_ALOUD: ...\nNEXT_ACTION: ...")
        return "\n".join(parts)

    parts = [
        ACTOR_SYSTEM_PROMPT,
        "",
        "--- WHO YOU ARE TODAY ---",
        persona_memory.strip()[:2200],
        "",
        f"CURRENT GOAL: {mission_goal.strip()}",
    ]
    if history:
        parts.append("\nRECENT MEMORY (last few moments):")
        for h in history[-6:]:
            parts.append(f"- {h['role']}: {h['text']}")
    if turn_prompt:
        parts.append(f"\nWHAT JUST HAPPENED: {turn_prompt.strip()}")
    if comprehension_probe:
        parts.append(f"\nCOMPREHENSION QUESTION (include <mental_model>...</mental_model>): {comprehension_probe.strip()}")
    parts.append(
        "\nReply ONLY with these XML tags:\n"
        "<latent_state>...</latent_state>\n"
        "<think_aloud>...</think_aloud>\n"
        "<next_action>...</next_action>"
        + ("\n<mental_model>...</mental_model>" if comprehension_probe else "")
    )
    return "\n".join(parts)
