"""FastHTML UI components for the prompt-driven TTS Playground (Apple HIG)."""

from __future__ import annotations

import json
from datetime import datetime

from fasthtml.common import (
    A,
    Audio,
    Body,
    Button,
    Code,
    Details,
    Div,
    Form,
    H1,
    H2,
    H3,
    Head,
    Header,
    Html,
    Input,
    Label,
    Li,
    Main,
    Meta,
    Option,
    P,
    Pre,
    Script,
    Section,
    Select,
    Small,
    Span,
    Strong,
    Style,
    Summary,
    Textarea,
    Title,
    Ul,
)

from tts_playground.catalog import GEMINI_VOICES, ModelInfo
from tts_playground.planner import NarrationPlan
from tts_playground.store import AppState, Take
from tts_playground.text_processing import parse_pronunciation_rules
from tts_playground.ui.styles import APPLE_CSS, APPLE_JS

STARTER_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "Warm Podcast",
        "Warm, conversational podcast host with relaxed pacing and natural pauses.",
    ),
    (
        "Crisp Keynote",
        "Measured, confident keynote presenter with crisp diction and deliberate pauses before key points.",
    ),
    (
        "Two-Host Discussion",
        "Turn this into a lively two-speaker podcast conversation between Maya and Alex exploring the key ideas.",
    ),
    (
        "Calm Audiobook",
        "Intimate, unhurried audiobook narrator with gentle, thoughtful delivery.",
    ),
)


def render_key_status_pills(st: AppState, oob: bool = False) -> Div:
    status = st.key_status()
    g_ok = bool(status["google_configured"])
    o_ok = bool(status["openrouter_configured"])
    m_ok = bool(status.get("mlx_available"))
    attrs: dict[str, object] = {"id": "key-status-pills", "cls": "topbar-actions"}
    if oob:
        attrs["hx_swap_oob"] = "true"
    return Div(
        Button(
            Span(cls=f"dot {'dot-ok' if g_ok else 'dot-warn'}"),
            "Google AI",
            type="button",
            cls="status-pill",
            onclick="openKeysModal()",
            title="Configure Google AI Studio API key",
        ),
        Button(
            Span(cls=f"dot {'dot-ok' if o_ok else 'dot-warn'}"),
            "OpenRouter",
            type="button",
            cls="status-pill",
            onclick="openKeysModal()",
            title="Configure OpenRouter API key",
        ),
        Span(
            Span(cls=f"dot {'dot-ok' if m_ok else 'dot-warn'}"),
            "Local MLX",
            cls="status-pill",
            title="mlx-audio installed locally" if m_ok else "Install mlx-audio>=0.6.2 to run local MLX models",
        ),
        A("API Docs", href="/api/docs", target="_blank", cls="icon-btn"),
        Button("◐", type="button", cls="icon-btn", onclick="toggleTheme()", title="Toggle Light / Dark appearance"),
        **attrs,
    )


def render_voice_options(model: ModelInfo, selected_voice: str = "") -> list:
    opts = []
    chosen = selected_voice or (model.voices[0].id if model.voices else "default")
    for v in model.voices:
        detail = f" — {v.trait}" if v.trait else ""
        gender = f" ({v.gender})" if v.gender else ""
        opts.append(Option(f"{v.name}{detail}{gender}", value=v.id, selected=(v.id == chosen)))
    return opts


def render_voice_section(
    model: ModelInfo,
    selected_voice: str = "",
    multi_speaker: bool = False,
    speaker1_name: str = "Maya",
    speaker1_voice: str = "Zephyr",
    speaker2_name: str = "Alex",
    speaker2_voice: str = "Charon",
) -> Div:
    is_google = model.provider == "google"
    is_mlx = model.provider == "mlx"
    supports_multi = model.supports_multi_speaker and (is_google or is_mlx)
    single_style = "display:none;" if (supports_multi and multi_speaker) else "display:block;"
    multi_style = "display:block;" if (supports_multi and multi_speaker) else "display:none;"

    gemini_opts_1 = [
        Option(f"{v.name} — {v.trait} ({v.gender})", value=v.id, selected=(v.id == speaker1_voice))
        for v in GEMINI_VOICES
    ]
    gemini_opts_2 = [
        Option(f"{v.name} — {v.trait} ({v.gender})", value=v.id, selected=(v.id == speaker2_voice))
        for v in GEMINI_VOICES
    ]

    multi_speaker_rows = (
        [
            Div(
                Div(
                    Label("Speaker 1 Name", cls="field-label"),
                    Input(type="text", name="speaker1_name", value=speaker1_name, placeholder="Maya"),
                ),
                Div(
                    Label("Speaker 1 Voice", cls="field-label"),
                    Select(*gemini_opts_1, name="speaker1_voice"),
                ),
                cls="field-row field-group",
            ),
            Div(
                Div(
                    Label("Speaker 2 Name", cls="field-label"),
                    Input(type="text", name="speaker2_name", value=speaker2_name, placeholder="Alex"),
                ),
                Div(
                    Label("Speaker 2 Voice", cls="field-label"),
                    Select(*gemini_opts_2, name="speaker2_voice"),
                ),
                cls="field-row field-group",
            ),
        ]
        if is_google
        else [
            Div(
                Div(
                    Label("Speaker 1 Name (<|speaker:0|>)", cls="field-label"),
                    Input(type="text", name="speaker1_name", value=speaker1_name, placeholder="Maya"),
                ),
                Div(
                    Label("Speaker 2 Name (<|speaker:1|>)", cls="field-label"),
                    Input(type="text", name="speaker2_name", value=speaker2_name, placeholder="Alex"),
                ),
                cls="field-row field-group",
            ),
        ]
    )

    return Div(
        Div(
            Label(
                Input(
                    type="checkbox",
                    name="multi_speaker",
                    value="true",
                    checked=multi_speaker,
                    onchange="toggleMultiSpeakerFields(this.checked)",
                    style="width:auto;margin-right:8px;",
                ),
                "Multi-speaker dialogue (2 voices)",
                style="display:flex;align-items:center;cursor:pointer;font-size:13.5px;font-weight:500;",
            ),
            cls="toggle-row",
        )
        if supports_multi
        else "",
        Div(
            Label("Voice", cls="field-label", fr="voice-select"),
            Select(*render_voice_options(model, selected_voice), name="voice", id="voice-select"),
            id="single-voice-wrap",
            cls="field-group",
            style=f"margin-top:8px;{single_style}",
        ),
        Div(
            *multi_speaker_rows,
            P(
                "Format script lines as ",
                Code(f"{speaker1_name}: ..."),
                " and ",
                Code(f"{speaker2_name}: ..."),
                " (converted to <|speaker:0|> / <|speaker:1|> for MLX)" if is_mlx else "",
                cls="card-subtitle",
            ),
            id="multi-speaker-wrap",
            style=f"margin-top:8px;{multi_style}",
        )
        if supports_multi
        else "",
        id="voice-section",
    )


def render_plan_form(st: AppState, provider: str = "google") -> Form:
    is_google = provider == "google"
    is_openrouter = provider == "openrouter"
    is_mlx = provider == "mlx"
    return Form(
        Input(type="hidden", name="provider", value=provider, id="provider-input"),
        Div(
            Div(
                Div(
                    H3("1. Source & Direction", cls="card-title"),
                    P("Paste text or drop a Markdown file, then describe how you want it narrated.", cls="card-subtitle"),
                ),
                Div(
                    Div(
                        Button(
                            "Google AI Studio",
                            type="button",
                            cls=f"seg-btn {'active' if is_google else ''}",
                            data_provider_btn="google",
                            onclick="selectProvider('google')",
                        ),
                        Button(
                            "OpenRouter",
                            type="button",
                            cls=f"seg-btn {'active' if is_openrouter else ''}",
                            data_provider_btn="openrouter",
                            onclick="selectProvider('openrouter')",
                        ),
                        Button(
                            "Local MLX",
                            type="button",
                            cls=f"seg-btn {'active' if is_mlx else ''}",
                            data_provider_btn="mlx",
                            onclick="selectProvider('mlx')",
                        ),
                        cls="segmented",
                    ),
                    Span(
                        Button(
                            Span("↻ Refresh"),
                            Span(cls="spinner spinner-dark htmx-indicator", id="refresh-spin"),
                            type="button",
                            cls="btn-secondary",
                            style="padding:5px 10px;font-size:12px;",
                            hx_post="/ui/refresh-openrouter",
                            hx_target="#openrouter-refresh-notice",
                            hx_swap="innerHTML",
                            hx_indicator="#refresh-spin",
                            title="Refresh live OpenRouter TTS catalog",
                        ),
                        id="refresh-openrouter-wrap",
                        style=f"display:{'inline-flex' if is_openrouter else 'none'};align-items:center;gap:6px;",
                    ),
                    style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;",
                ),
                cls="card-header",
            ),
            Div(id="openrouter-refresh-notice"),
            Div(
                Div(
                    Label("Source Text or Markdown", cls="field-label", fr="source-text", style="margin:0;"),
                    Div(
                        Span("", id="loaded-file-badge", cls="badge badge-green", style="display:none;"),
                        Span("0 words · 0 chars", id="source-stats", cls="badge"),
                        Label(
                            "Upload .md / .txt",
                            Input(
                                type="file",
                                accept=".md,.markdown,.txt,text/markdown,text/plain",
                                onchange="handleFileInput(this)",
                                style="display:none;",
                            ),
                            cls="file-upload-btn",
                        ),
                        style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;",
                    ),
                    style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;flex-wrap:wrap;",
                ),
                Div(
                    Textarea(
                        name="source_text",
                        id="source-text",
                        cls="script-box",
                        placeholder="Paste plain text or a Markdown document here — or drag & drop a .md / .txt file...",
                        oninput="updateSourceStats()",
                        required=True,
                    ),
                    id="source-drop-zone",
                    cls="drop-zone",
                    ondragover="handleDropZoneDragOver(event)",
                    ondragleave="handleDropZoneDragLeave()",
                    ondrop="handleDropZoneDrop(event)",
                ),
                cls="field-group",
            ),
            Div(
                Label("How should this be narrated?", cls="field-label", fr="narration-prompt"),
                Textarea(
                    name="narration_prompt",
                    id="narration-prompt",
                    rows="2",
                    placeholder="e.g. Warm, unhurried podcast narrator with crisp pauses before headings — or turn this into a two-host discussion.",
                ),
                Div(
                    *[
                        Button(
                            label,
                            type="button",
                            cls="chip chip-sans",
                            onclick=f"setNarrationPrompt({prompt_text!r})",
                        )
                        for label, prompt_text in STARTER_PROMPTS
                    ],
                    cls="chip-row",
                ),
                cls="field-group",
                style="margin-bottom:0;",
            ),
            Div(
                Button(
                    Span("Plan Narration"),
                    Span(cls="spinner htmx-indicator", id="plan-spinner"),
                    type="submit",
                    cls="btn-primary",
                ),
                Button(
                    "Manual settings",
                    type="button",
                    cls="btn-secondary",
                    hx_post="/ui/manual-plan",
                    hx_include="#plan-form",
                    hx_target="#plan-review-area",
                    hx_swap="innerHTML",
                    title="Skip LLM planner and configure settings manually",
                ),
                cls="action-row",
            ),
            cls="card",
        ),
        id="plan-form",
        hx_post="/ui/plan",
        hx_target="#plan-review-area",
        hx_swap="innerHTML",
        hx_indicator="#plan-spinner",
    )


def render_plan_placeholder() -> Div:
    return Div(
        H3("2. Planned Narration", cls="card-title"),
        P(
            "Paste text or drop a Markdown file above, describe the style you want, and click Plan Narration. "
            "Gemini Flash-Lite will choose the right model, voice, director's notes, and spoken script for you to review before generating.",
            cls="card-subtitle",
            style="margin-top:6px;",
        ),
        cls="card",
    )


def render_plan_review_card(
    st: AppState,
    plan: NarrationPlan,
    *,
    narration_prompt: str = "",
    open_overrides: bool = False,
) -> Form:
    models = st.get_models(plan.provider)
    selected_model = next((m for m in models if m.id == plan.model), models[0])
    is_google = plan.provider == "google"
    is_openrouter = plan.provider == "openrouter"
    provider_label = (
        "Google AI Studio"
        if is_google
        else ("Local MLX" if plan.provider == "mlx" else "OpenRouter")
    )
    if plan.multi_speaker and plan.provider == "mlx":
        voice_label = f"{plan.speaker1_name} (<|speaker:0|>) & {plan.speaker2_name} (<|speaker:1|>)"
    elif plan.multi_speaker:
        voice_label = f"{plan.speaker1_name} ({plan.speaker1_voice}) & {plan.speaker2_name} ({plan.speaker2_voice})"
    else:
        voice_label = plan.voice
    chunk_label = "1 chunk" if plan.chunk_count == 1 else f"{plan.chunk_count} chunks · stitched"

    badges = [
        Span(provider_label, cls="badge badge-blue"),
        Span(selected_model.name, cls="badge", style="font-family:var(--font-mono);"),
        Span(f"Voice: {voice_label}", cls="badge"),
        Span(chunk_label, cls="badge badge-green" if plan.chunk_count == 1 else "badge badge-amber"),
        Span(plan.response_format.upper(), cls="badge"),
    ]
    if is_openrouter and abs(plan.speed - 1.0) > 0.01:
        badges.append(Span(f"{plan.speed:.2f}× speed", cls="badge"))
    if plan.planner_model and plan.planner_model != "manual":
        badges.append(Span(f"Planned by {plan.planner_model}", cls="badge"))

    pron_rules = parse_pronunciation_rules(plan.pronunciation_rules_raw)
    model_options = [
        Option(f"{m.name} ({m.id})", value=m.id, selected=(m.id == selected_model.id))
        for m in models
    ]

    override_fields = [
        Div(
            Label("Adapted Spoken Script", cls="field-label", fr="adapted-script-input"),
            Textarea(
                plan.adapted_script,
                name="text",
                id="adapted-script-input",
                cls="script-box",
                required=True,
            ),
            cls="field-group",
        ),
        Div(
            Label("Model", cls="field-label", fr="model-select"),
            Select(
                *model_options,
                name="model",
                id="model-select",
                hx_get=f"/ui/voices?provider={plan.provider}",
                hx_include="#synthesis-form",
                hx_target="#voice-section",
                hx_swap="outerHTML",
                hx_trigger="change",
            ),
            cls="field-group",
        ),
        render_voice_section(
            selected_model,
            selected_voice=plan.voice,
            multi_speaker=plan.multi_speaker,
            speaker1_name=plan.speaker1_name,
            speaker1_voice=plan.speaker1_voice,
            speaker2_name=plan.speaker2_name,
            speaker2_voice=plan.speaker2_voice,
        ),
        Div(
            Label("Director's Notes / Style Instructions", cls="field-label", fr="style-instructions"),
            Textarea(
                plan.style_instructions,
                name="style_instructions",
                id="style-instructions",
                rows="3",
            ),
            cls="field-group",
            style="margin-top:10px;",
        ),
        Div(
            Label("Pronunciation Lexicon (term => phonetic)", cls="field-label", fr="pronunciation-rules"),
            Textarea(
                plan.pronunciation_rules_raw,
                name="pronunciation_rules_raw",
                id="pronunciation-rules",
                cls="mono-box",
                placeholder="Kubernetes => Koo-ber-NET-eez",
            ),
            cls="field-group",
        ),
    ]

    if is_openrouter:
        override_fields.extend(
            [
                Div(
                    Div(
                        Label("Speed", cls="field-label", fr="speed-range", style="margin:0;"),
                        Span(f"{plan.speed:.2f}×", id="speed-val", cls="badge"),
                        style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;",
                    ),
                    Div(
                        Input(
                            type="range",
                            name="speed",
                            id="speed-range",
                            min="0.5",
                            max="2.0",
                            step="0.05",
                            value=f"{plan.speed:.2f}",
                            oninput="updateSpeedLabel(this.value)",
                        ),
                        cls="range-wrap",
                    ),
                    cls="field-group",
                ),
                Div(
                    Label("Audio Format", cls="field-label", fr="format-select"),
                    Select(
                        *[
                            Option(
                                {"mp3": "MP3 (compact)", "wav": "WAV (uncompressed)", "pcm": "PCM → WAV (24 kHz)"}.get(fmt, fmt.upper()),
                                value=fmt,
                                selected=(plan.response_format == fmt),
                            )
                            for fmt in (selected_model.formats or ("mp3", "wav", "pcm"))
                        ],
                        name="response_format",
                        id="format-select",
                    ),
                    cls="field-group",
                ),
                Div(
                    Label(
                        Input(
                            type="checkbox",
                            name="strip_gemini_tags",
                            value="true",
                            checked=True,
                            style="width:auto;margin-right:8px;",
                        ),
                        "Convert Gemini <pause> tags to natural punctuation",
                        style="display:flex;align-items:center;cursor:pointer;font-size:12.5px;color:var(--text-secondary);",
                    ),
                ),
            ]
        )
    else:
        override_fields.append(Input(type="hidden", name="response_format", value="wav"))
        override_fields.append(Input(type="hidden", name="speed", value="1.0"))

    return Form(
        Input(type="hidden", name="provider", value=plan.provider),
        Input(type="hidden", name="narration_prompt", value=narration_prompt),
        Input(type="hidden", name="rationale", value=plan.rationale),
        Input(type="hidden", name="adaptation_steps_json", value=json.dumps(plan.adaptation_steps)),
        Div(
            Div(
                Div(
                    H3("2. Planned Narration", cls="card-title"),
                    P("Review the settings and adapted script below, or expand to override.", cls="card-subtitle"),
                ),
                cls="card-header",
            ),
            Div(*badges, cls="meta-row"),
            Div(
                P("Why these settings", cls="plan-section-label"),
                P(plan.rationale, style="margin:0;font-size:14px;"),
                cls="plan-section",
            )
            if plan.rationale
            else "",
            Div(
                P("Director's Notes", cls="plan-section-label"),
                Pre(plan.style_instructions, cls="code-block", style="margin:0;"),
                cls="plan-section",
            )
            if plan.style_instructions
            else "",
            Div(
                P("Adaptation steps applied", cls="plan-section-label"),
                Ul(*[Li(step) for step in plan.adaptation_steps], cls="step-list"),
                cls="plan-section",
            )
            if plan.adaptation_steps
            else "",
            Div(
                P("Pronunciation rules", cls="plan-section-label"),
                Div(
                    *[Span(f"{r.term} → {r.phonetic}", cls="badge badge-amber") for r in pron_rules],
                    cls="meta-row",
                    style="margin:0;",
                ),
                cls="plan-section",
            )
            if pron_rules
            else "",
            Div(
                P("Adapted spoken script", cls="plan-section-label"),
                Pre(plan.adapted_script, cls="script-preview"),
                cls="plan-section",
            ),
            Details(
                Summary("Edit settings & script"),
                Div(*override_fields, cls="override-body"),
                cls="override-drawer",
                open=open_overrides,
            ),
            Div(
                Button(
                    Span("Generate Speech"),
                    Span(cls="spinner htmx-indicator", id="gen-spinner"),
                    type="submit",
                    cls="btn-primary",
                ),
                cls="action-row",
            ),
            cls="card",
        ),
        id="synthesis-form",
        hx_post="/ui/synthesize",
        hx_target="#synthesis-output",
        hx_swap="innerHTML",
        hx_indicator="#gen-spinner",
    )


def render_take_card(take: Take, is_latest: bool = False) -> Div:
    provider_label = (
        "Google AI Studio"
        if take.provider == "google"
        else ("Local MLX" if take.provider == "mlx" else "OpenRouter")
    )
    ts = datetime.fromtimestamp(take.created_at).strftime("%H:%M:%S")
    meta_badges = [
        Span(provider_label, cls="badge badge-blue"),
        Span(take.model, cls="badge", style="font-family:var(--font-mono);"),
        Span(f"Voice: {take.speaker_summary}", cls="badge"),
        Span(f"{take.latency_ms} ms", cls="badge badge-green"),
        Span(f"{take.size_kb} KB · {take.file_ext.upper()}", cls="badge"),
    ]
    if take.duration_seconds is not None:
        meta_badges.append(Span(f"{take.duration_seconds}s", cls="badge"))
    meta_badges.append(
        Span(
            "1 chunk" if take.chunk_count == 1 else f"{take.chunk_count} chunks",
            cls="badge" if take.chunk_count == 1 else "badge badge-amber",
        )
    )
    if take.provider == "openrouter" and abs(take.speed - 1.0) > 0.01:
        meta_badges.append(Span(f"{take.speed:.2f}×", cls="badge"))

    pron_badges = (
        Div(
            Small("Applied lexicon: ", style="color:var(--text-secondary);margin-right:4px;"),
            *[Span(p, cls="badge badge-amber") for p in take.applied_pronunciations],
            cls="meta-row",
            style="margin-top:4px;",
        )
        if take.applied_pronunciations
        else ""
    )

    subtitle_text = (
        f"Prompt: {take.narration_prompt}"
        if take.narration_prompt
        else take.text[:140] + ("…" if len(take.text) > 140 else "")
    )

    detail_blocks: list[object] = []
    if take.narration_prompt:
        detail_blocks.extend([Strong("Narration prompt:"), Pre(take.narration_prompt, cls="code-block")])
    if take.rationale:
        detail_blocks.extend([Strong("Why these settings:"), Pre(take.rationale, cls="code-block")])
    if take.adaptation_steps:
        detail_blocks.extend(
            [
                Strong("Adaptation steps:"),
                Ul(*[Li(s) for s in take.adaptation_steps], cls="step-list", style="margin:6px 0 10px;"),
            ]
        )
    if take.style_instructions:
        detail_blocks.extend([Strong("Style / Director's Notes:"), Pre(take.style_instructions, cls="code-block")])
    detail_blocks.extend([Strong("Spoken text:"), Pre(take.effective_text, cls="code-block")])

    return Div(
        Div(
            Div(
                H3("Latest Take" if is_latest else f"Take · {ts}", cls="card-title"),
                P(subtitle_text, cls="card-subtitle"),
            ),
            Div(
                A(
                    "Download",
                    href=f"/api/takes/{take.id}/audio?download=1",
                    cls="btn-secondary",
                ),
                Button(
                    "Delete",
                    type="button",
                    cls="btn-secondary btn-danger",
                    hx_delete=f"/ui/takes/{take.id}",
                    hx_target="#takes-list",
                    hx_swap="outerHTML",
                )
                if not is_latest
                else "",
                style="display:flex;gap:6px;",
            ),
            cls="card-header",
        ),
        Div(*meta_badges, cls="meta-row"),
        Audio(controls=True, preload="metadata", src=f"/api/takes/{take.id}/audio"),
        pron_badges,
        Details(
            Summary("Inspect prompt, settings & spoken transcript", style="font-size:12.5px;color:var(--text-secondary);cursor:pointer;margin-top:6px;"),
            Div(*detail_blocks, style="margin-top:8px;font-size:13px;"),
        ),
        cls="card",
        id=f"take-{take.id}" if not is_latest else "latest-take-card",
    )


def render_takes_list(takes: list[Take], oob: bool = False) -> Div:
    attrs: dict[str, object] = {"id": "takes-list"}
    if oob:
        attrs["hx_swap_oob"] = "true"

    if not takes:
        return Div(
            Div(
                H3("No takes yet", style="margin:0 0 6px;"),
                P("Plan and generate speech in the Studio to compare takes side by side."),
                cls="card empty-state",
            ),
            **attrs,
        )

    return Div(
        Div(
            Div(
                H2(f"Recent Takes ({len(takes)})", style="margin:0;font-size:20px;font-weight:600;"),
                P("Compare takes, prompts, and settings side-by-side.", cls="card-subtitle"),
            ),
            Button(
                "Clear All",
                type="button",
                cls="btn-secondary btn-danger",
                hx_delete="/ui/takes",
                hx_target="#takes-list",
                hx_swap="outerHTML",
            ),
            style="display:flex;align-items:center;justify-content:space-between;margin-bottom:16px;",
        ),
        Div(*[render_take_card(t, is_latest=False) for t in takes], cls="takes-grid"),
        **attrs,
    )


def render_takes_badge(count: int, oob: bool = False) -> Span:
    attrs: dict[str, object] = {"id": "takes-count-badge", "cls": "badge badge-blue"}
    if oob:
        attrs["hx_swap_oob"] = "true"
    return Span(str(count), **attrs)


def render_keys_modal(st: AppState, saved_message: str = "") -> Div:
    status = st.key_status()
    g_hint = f"Configured ({status['google_hint']})" if status["google_configured"] else "Not configured"
    o_hint = f"Configured ({status['openrouter_hint']})" if status["openrouter_configured"] else "Not configured"

    return Div(
        Div(
            Div(
                Div(
                    H2("API Keys", style="margin:0;font-size:20px;font-weight:600;"),
                    P("Keys stay local on your machine. Each provider uses its own key for both planning and speech generation.", cls="card-subtitle"),
                ),
                Button("Done", type="button", cls="btn-secondary", onclick="closeKeysModal()"),
                cls="card-header",
            ),
            Div(saved_message, cls="tip-banner") if saved_message else "",
            Form(
                Div(
                    Div(
                        Label("Google AI Studio (GEMINI_API_KEY)", cls="field-label", style="margin:0;"),
                        Span(g_hint, cls=f"badge {'badge-green' if status['google_configured'] else 'badge-amber'}"),
                        style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;",
                    ),
                    Input(
                        type="password",
                        name="gemini_api_key",
                        placeholder="AIza... (leave blank to keep existing)",
                        autocomplete="off",
                    ),
                    cls="field-group",
                ),
                Div(
                    Div(
                        Label("OpenRouter (OPENROUTER_API_KEY)", cls="field-label", style="margin:0;"),
                        Span(o_hint, cls=f"badge {'badge-green' if status['openrouter_configured'] else 'badge-amber'}"),
                        style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;",
                    ),
                    Input(
                        type="password",
                        name="openrouter_api_key",
                        placeholder="sk-or-v1-... (leave blank to keep existing)",
                        autocomplete="off",
                    ),
                    cls="field-group",
                ),
                Div(
                    Label(
                        Input(
                            type="checkbox",
                            name="persist_env",
                            value="true",
                            checked=True,
                            style="width:auto;margin-right:8px;",
                        ),
                        "Save to local .env file (gitignored)",
                        style="display:flex;align-items:center;cursor:pointer;font-size:13px;",
                    ),
                    style="margin:14px 0 18px;",
                ),
                Button("Save API Keys", type="submit", cls="btn-primary"),
                hx_post="/ui/keys",
                hx_target="#keys-modal-content",
                hx_swap="outerHTML",
            ),
            id="keys-modal-content",
            cls="modal-sheet",
            onclick="event.stopPropagation()",
        ),
        id="keys-modal",
        cls="modal-backdrop",
        onclick="closeKeysModal()",
    )


def render_page(st: AppState) -> Html:
    takes = st.list_takes()
    return Html(
        Head(
            Meta(charset="utf-8"),
            Meta(name="viewport", content="width=device-width, initial-scale=1"),
            Title("TTS Playground"),
            Script(src="https://unpkg.com/htmx.org@2.0.4"),
            Style(APPLE_CSS),
        ),
        Body(
            Header(
                Div(
                    Div(
                        Span("〰", cls="brand-icon"),
                        Span("TTS Playground"),
                        cls="brand",
                    ),
                    Div(
                        Button("Studio", type="button", cls="active", data_tab_btn="studio", onclick="switchTab('studio')"),
                        Button(
                            "Takes ",
                            render_takes_badge(len(takes)),
                            type="button",
                            data_tab_btn="takes",
                            onclick="switchTab('takes')",
                        ),
                        cls="segmented",
                    ),
                    render_key_status_pills(st),
                    cls="topbar-inner",
                ),
                cls="topbar",
            ),
            Main(
                # Studio Tab
                Section(
                    Div(
                        Div(
                            H1("Speech Studio"),
                            P("Drop in text or Markdown, describe how you want it narrated, and let Gemini Flash-Lite pick the settings."),
                            cls="hero-header",
                        ),
                        render_plan_form(st),
                        Div(render_plan_placeholder(), id="plan-review-area"),
                        Div(id="synthesis-output"),
                        cls="studio-stack",
                    ),
                    data_tab_panel="studio",
                ),
                # Takes Tab
                Section(
                    render_takes_list(takes),
                    data_tab_panel="takes",
                    cls="hidden-tab",
                ),
                cls="container",
            ),
            render_keys_modal(st),
            Script(APPLE_JS),
        ),
        lang="en",
    )
