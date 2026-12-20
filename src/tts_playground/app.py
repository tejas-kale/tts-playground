"""Main ASGI application: FastHTML web UI with FastAPI REST backend mounted at /api."""

from __future__ import annotations

import json
import re

from fasthtml.common import Button, Div, Mount, P, Request, fast_app

from tts_playground.api import create_api_app, perform_synthesis
from tts_playground.catalog import normalize_provider
from tts_playground.chunking import chunk_script_for_provider
from tts_playground.planner import NarrationPlan, plan_narration
from tts_playground.providers import ProviderError, SynthesisRequest
from tts_playground.store import AppState, state as default_state
from tts_playground.ui.components import (
    render_key_status_pills,
    render_keys_modal,
    render_page,
    render_plan_review_card,
    render_take_card,
    render_takes_badge,
    render_takes_list,
    render_voice_section,
)


def create_app(app_state: AppState | None = None):
    st = app_state or default_state
    api_app = create_api_app(st)

    app, rt = fast_app(
        pico=False,
        default_hdrs=False,
        routes=[Mount("/api", app=api_app)],
    )

    @rt("/")
    async def index():
        return render_page(st)

    @rt("/ui/voices")
    async def ui_voices(
        provider: str = "google",
        model: str = "",
        voice: str = "",
        multi_speaker: str = "",
        speaker1_name: str = "Maya",
        speaker1_voice: str = "Zephyr",
        speaker2_name: str = "Alex",
        speaker2_voice: str = "Charon",
    ):
        clean_provider = normalize_provider(provider)
        models = st.get_models(clean_provider)
        if not models:
            return Div("No models available for this provider.", id="voice-section", cls="error-banner")
        selected = next((m for m in models if m.id == model), models[0])
        return render_voice_section(
            selected,
            selected_voice=voice,
            multi_speaker=bool(multi_speaker) and clean_provider in ("google", "mlx"),
            speaker1_name=speaker1_name or "Maya",
            speaker1_voice=speaker1_voice or "Zephyr",
            speaker2_name=speaker2_name or "Alex",
            speaker2_voice=speaker2_voice or "Charon",
        )

    @rt("/ui/refresh-openrouter", methods=["POST"])
    async def ui_refresh_openrouter():
        models, is_live = await st.refresh_openrouter_models()
        notice = (
            f"Loaded {len(models)} live TTS models from OpenRouter."
            if is_live
            else "Could not reach OpenRouter live catalog; using curated fallback models."
        )
        return P(notice, cls="card-subtitle", style="color:var(--green-text);margin:0 0 10px;")

    @rt("/ui/plan", methods=["POST"])
    async def ui_plan(request: Request):
        form = await request.form()
        provider = normalize_provider(str(form.get("provider") or "google"))
        source_text = str(form.get("source_text") or "")
        narration_prompt = str(form.get("narration_prompt") or "")

        try:
            plan = await plan_narration(
                source_text=source_text,
                narration_prompt=narration_prompt,
                provider=provider,
                models=st.get_models(provider),
                api_key=st.gemini_api_key,
                openrouter_api_key=st.openrouter_api_key,
            )
        except ProviderError as exc:
            return Div(
                Div(exc.message, cls="error-banner", style="margin-top:0;"),
                Div(
                    Button(
                        "Configure API Keys",
                        type="button",
                        cls="btn-secondary",
                        onclick="openKeysModal()",
                    ),
                    Button(
                        "Continue with manual settings",
                        type="button",
                        cls="btn-secondary",
                        hx_post="/ui/manual-plan",
                        hx_include="#plan-form",
                        hx_target="#plan-review-area",
                        hx_swap="innerHTML",
                    ),
                    style="display:flex;gap:8px;margin-top:10px;",
                ),
                cls="card",
            )
        except Exception as exc:
            return Div(f"Unexpected planning error: {exc}", cls="error-banner")

        return render_plan_review_card(st, plan, narration_prompt=narration_prompt, open_overrides=False)

    @rt("/ui/manual-plan", methods=["POST"])
    async def ui_manual_plan(request: Request):
        form = await request.form()
        provider = normalize_provider(str(form.get("provider") or "google"))
        source_text = str(form.get("source_text") or "").strip()
        narration_prompt = str(form.get("narration_prompt") or "").strip()
        models = st.get_models(provider)
        if not models:
            return Div("No models available for this provider.", cls="error-banner")
        default_model = models[0]
        default_voice = default_model.voices[0].id if default_model.voices else "default"
        multi_speaker = False
        adapted_script = source_text
        steps = ["Manual mode — no automatic text adaptation applied"]
        if provider == "mlx" and narration_prompt:
            low = narration_prompt.lower()
            if (
                "two-speaker" in low
                or "two-host" in low
                or "2-speaker" in low
                or "dialogue" in low
                or re.search(r"\bconversation\b", low)
            ):
                multi_speaker = True
                steps = ["Manual MLX mode — enabled 2-speaker dialogue (<|speaker:0|>/<|speaker:1|>)"]
            elif not adapted_script.lstrip().startswith("["):
                cue = None
                if "audiobook" in low or "unhurried" in low or "calm" in low:
                    cue = "[calm]"
                elif "keynote" in low or "confident" in low or "crisp" in low:
                    cue = "[confident]"
                elif "podcast" in low or "warm" in low or "conversational" in low:
                    cue = "[warm]"
                if cue:
                    adapted_script = f"{cue} {adapted_script}"
                    steps = [f"Manual MLX mode — added inline delivery cue {cue}"]

        chunks = chunk_script_for_provider(adapted_script, provider)

        plan = NarrationPlan(
            provider=provider,
            model=default_model.id,
            voice=default_voice,
            style_instructions=narration_prompt,
            speed=1.0,
            response_format="wav" if provider in ("google", "mlx") else default_model.default_format,
            multi_speaker=multi_speaker,
            speaker1_name="Maya",
            speaker1_voice="Zephyr",
            speaker2_name="Alex",
            speaker2_voice="Charon",
            pronunciation_rules_raw="",
            adapted_script=adapted_script,
            adaptation_steps=steps,
            rationale="Manual configuration selected; edit settings and script below.",
            planner_model="manual",
            chunk_count=max(1, len(chunks)),
        )
        return render_plan_review_card(st, plan, narration_prompt=narration_prompt, open_overrides=True)

    @rt("/ui/keys", methods=["POST"])
    async def ui_save_keys(request: Request):
        form = await request.form()
        gemini_key = str(form.get("gemini_api_key") or "")
        openrouter_key = str(form.get("openrouter_api_key") or "")
        persist_env = bool(form.get("persist_env"))
        st.update_keys(
            gemini_api_key=gemini_key or None,
            openrouter_api_key=openrouter_key or None,
            persist_env=persist_env,
        )
        msg = "API keys updated" + (" and saved to .env." if persist_env else " for this session.")
        modal = render_keys_modal(st, saved_message=msg)
        return modal.children[0], render_key_status_pills(st, oob=True)

    @rt("/ui/synthesize", methods=["POST"])
    async def ui_synthesize(request: Request):
        form = await request.form()
        provider = normalize_provider(str(form.get("provider") or "google"))
        model = str(form.get("model") or "")
        text = str(form.get("text") or "")
        voice = str(form.get("voice") or "Kore")
        style_instructions = str(form.get("style_instructions") or "")
        pronunciation_rules_raw = str(form.get("pronunciation_rules_raw") or "")
        multi_speaker = bool(form.get("multi_speaker")) and provider in ("google", "mlx")
        speaker1_name = str(form.get("speaker1_name") or "Maya")
        speaker1_voice = str(form.get("speaker1_voice") or "Zephyr")
        speaker2_name = str(form.get("speaker2_name") or "Alex")
        speaker2_voice = str(form.get("speaker2_voice") or "Charon")
        response_format = str(form.get("response_format") or ("wav" if provider in ("google", "mlx") else "mp3"))
        strip_tags = bool(form.get("strip_gemini_tags"))
        narration_prompt = str(form.get("narration_prompt") or "")
        rationale = str(form.get("rationale") or "")
        raw_steps = str(form.get("adaptation_steps_json") or "[]")
        try:
            parsed_steps = json.loads(raw_steps)
            adaptation_steps = [str(s) for s in parsed_steps] if isinstance(parsed_steps, list) else []
        except json.JSONDecodeError:
            adaptation_steps = []
        try:
            speed = float(form.get("speed") or 1.0)
        except ValueError:
            speed = 1.0

        req = SynthesisRequest(
            provider=provider,
            model=model,
            text=text,
            voice=voice,
            style_instructions=style_instructions,
            speed=speed,
            response_format=response_format,
            multi_speaker=multi_speaker,
            speaker1_name=speaker1_name,
            speaker1_voice=speaker1_voice,
            speaker2_name=speaker2_name,
            speaker2_voice=speaker2_voice,
            strip_gemini_tags=strip_tags,
            pronunciation_rules_raw=pronunciation_rules_raw,
            narration_prompt=narration_prompt,
            rationale=rationale,
            adaptation_steps=adaptation_steps,
        )

        try:
            take = await perform_synthesis(req, st)
        except ProviderError as exc:
            return Div(exc.message, cls="error-banner")
        except Exception as exc:
            return Div(f"Unexpected synthesis error: {exc}", cls="error-banner")

        takes = st.list_takes()
        return (
            render_take_card(take, is_latest=True),
            render_takes_list(takes, oob=True),
            render_takes_badge(len(takes), oob=True),
        )

    @rt("/ui/takes/{take_id}", methods=["DELETE"])
    async def ui_delete_take(take_id: str):
        st.delete_take(take_id)
        takes = st.list_takes()
        return render_takes_list(takes), render_takes_badge(len(takes), oob=True)

    @rt("/ui/takes", methods=["DELETE"])
    async def ui_clear_takes():
        st.clear_takes()
        return render_takes_list([]), render_takes_badge(0, oob=True)

    return app


app = create_app()
