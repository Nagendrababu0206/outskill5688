from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import re
from typing import Optional
import urllib.error
import urllib.request
import wave

from pydantic import BaseModel, Field

from crewai.tools import BaseTool


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def _resolve_project_path(path: str) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate

    resolved = candidate.resolve()
    project_root = PROJECT_ROOT.resolve()
    if resolved != project_root and project_root not in resolved.parents:
        raise ValueError("Path must stay inside the project directory.")
    return resolved


class SearchToolInput(BaseModel):
    query: str = Field(..., description="Topic or question to summarize.")


class SearchTool(BaseTool):
    name: str = "local_search_helper"
    description: str = (
        "Use this when you need a safe fallback summary prompt for research planning. "
        "It does not browse the web; it returns guidance for what to research next."
    )
    args_schema: type[BaseModel] = SearchToolInput

    def _run(self, query: str) -> str:
        return (
            f"No live web search is configured in this project for '{query}'. "
            "Use existing task context, user-provided notes, or add a real search tool "
            "if internet-backed research is required."
        )


class FileWriterToolInput(BaseModel):
    path: str = Field(..., description="Project-relative file path to write.")
    content: str = Field(..., description="Full file contents to save.")
    append: bool = Field(False, description="Append instead of overwriting.")


class FileWriterTool(BaseTool):
    name: str = "safe_file_writer"
    description: str = (
        "Write text files inside the current project. Use project-relative paths such as "
        "'outputs/script.md'."
    )
    args_schema: type[BaseModel] = FileWriterToolInput

    def _run(self, path: str, content: str, append: bool = False) -> str:
        target = _resolve_project_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        with target.open(mode, encoding="utf-8") as handle:
            handle.write(content)
        return f"Saved content to {target.relative_to(PROJECT_ROOT)}"


class FileReadToolInput(BaseModel):
    path: str = Field(..., description="Project-relative file path to read.")


class FileReadTool(BaseTool):
    name: str = "safe_file_reader"
    description: str = "Read a UTF-8 text file from inside the current project."
    args_schema: type[BaseModel] = FileReadToolInput

    def _run(self, path: str) -> str:
        target = _resolve_project_path(path)
        if not target.exists():
            return f"File not found: {target.relative_to(PROJECT_ROOT)}"
        return target.read_text(encoding="utf-8")


class GeminiVoiceToolInput(BaseModel):
    script_text: str = Field(..., description="Podcast script text to convert.")
    output_path: Optional[str] = Field(
        default=None,
        description="Optional project-relative output path for the generated WAV file.",
    )


class GeminiVoiceTool(BaseTool):
    name: str = "gemini_voice_tool"
    description: str = "Generate podcast audio with Gemini TTS and save it as a WAV file in the project."
    args_schema: type[BaseModel] = GeminiVoiceToolInput

    def _speaker_names(self, script_text: str) -> list[str]:
        speakers: list[str] = []
        for line in script_text.splitlines():
            match = re.match(r"^\s*([A-Za-z][A-Za-z0-9 _.-]{0,40})\s*:", line)
            if not match:
                continue
            speaker = match.group(1).strip()
            if speaker not in speakers:
                speakers.append(speaker)
            if len(speakers) == 2:
                break
        return speakers

    def _save_wave_file(
        self,
        filename: Path,
        pcm_data: bytes,
        channels: int = 1,
        rate: int = 24000,
        sample_width: int = 2,
    ) -> None:
        with wave.open(str(filename), "wb") as wav_file:
            wav_file.setnchannels(channels)
            wav_file.setsampwidth(sample_width)
            wav_file.setframerate(rate)
            wav_file.writeframes(pcm_data)

    def _run(self, script_text: str, output_path: Optional[str] = None) -> str:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            return (
                "Gemini API key not found in environment. Set GEMINI_API_KEY or GOOGLE_API_KEY "
                "and run the crew again."
            )

        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        target = _resolve_project_path(output_path or "outputs/podcast.wav")
        target.parent.mkdir(parents=True, exist_ok=True)

        speakers = self._speaker_names(script_text)
        prompt = "TTS the following podcast conversation exactly as written:\n\n" + script_text.strip()
        voice_names = ["Kore", "Puck"]

        generation_config: dict[str, object] = {
            "responseModalities": ["AUDIO"],
        }

        if len(speakers) >= 2:
            generation_config["speechConfig"] = {
                "multiSpeakerVoiceConfig": {
                    "speakerVoiceConfigs": [
                        {
                            "speaker": speakers[0],
                            "voiceConfig": {
                                "prebuiltVoiceConfig": {"voiceName": voice_names[0]}
                            },
                        },
                        {
                            "speaker": speakers[1],
                            "voiceConfig": {
                                "prebuiltVoiceConfig": {"voiceName": voice_names[1]}
                            },
                        },
                    ]
                }
            }
        else:
            generation_config["speechConfig"] = {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {"voiceName": voice_names[0]}
                }
            }

        model = os.getenv("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts")
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": generation_config,
            "model": model,
        }

        request = urllib.request.Request(
            url=f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                response_payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            return f"Gemini TTS request failed with HTTP {exc.code}: {error_body}"
        except urllib.error.URLError as exc:
            return f"Gemini TTS request failed: {exc.reason}"

        try:
            encoded_audio = response_payload["candidates"][0]["content"]["parts"][0]["inlineData"]["data"]
        except (KeyError, IndexError, TypeError):
            return f"Gemini TTS response did not contain audio data: {response_payload}"

        pcm_data = base64.b64decode(encoded_audio)
        self._save_wave_file(target, pcm_data)
        return f"Saved Gemini TTS audio to {target.relative_to(PROJECT_ROOT)}"


search_tool = SearchTool()
file_writer_tool = FileWriterTool()
file_read_tool = FileReadTool()
gemini_voice_tool = GeminiVoiceTool()
