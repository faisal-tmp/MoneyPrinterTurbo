#!/usr/bin/env python3
"""
Headless automated faceless video pipeline for MoneyPrinterTurbo.

Supports three modes:
  - roblox:      9:16 (1080x1920), ~40s Roblox "huss huss" story Reels via Pollinations.ai + smooth zoom/pan
  - science:     9:16 (1080x1920), 30-40s science explainers via Pexels vertical stock clips
  - documentary: 16:9 (1920x1080), 3-5 min documentaries via Pexels landscape clips + optional Pollinations.ai

Uses MoneyPrinterTurbo's native pipeline (edge-tts voiceover, synced burned-in captions, BGM, VideoParams/task.start),
Google Gemini API (GEMINI_API_KEY) for scripts and publishing metadata, and optional YouTube / Instagram auto-upload.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import requests
from loguru import logger
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Import app.config before moviepy so IMAGEIO_FFMPEG_EXE and runtime paths initialize cleanly.
from app.config import config  # noqa: E402
from app.models.schema import (  # noqa: E402
    ImageMotion,
    MaterialInfo,
    VideoAspect,
    VideoConcatMode,
    VideoFitMode,
    VideoParams,
    VideoTransitionMode,
)
from app.services import material, task as tm, voice as voice_service  # noqa: E402
from app.utils import utils  # noqa: E402

QUEUE_FILES: dict[str, Path] = {
    "roblox": REPO_ROOT / "roblox_topics.txt",
    "science": REPO_ROOT / "science_topics.txt",
    "documentary": REPO_ROOT / "documentary_topics.txt",
}

DEFAULT_VOICES: dict[str, tuple[str, float]] = {
    "roblox": ("en-US-AndrewMultilingualNeural-Male", 1.10),
    "science": ("en-US-AriaNeural-Female", 1.05),
    "documentary": ("en-US-AndrewMultilingualNeural-Male", 0.98),
}

YOUTUBE_CATEGORIES: dict[str, str] = {
    "roblox": "20",       # Gaming
    "science": "28",      # Science & Technology
    "documentary": "27",  # Education
}

HTTP_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


# ---------------------------------------------------------------------------
# Queue management
# ---------------------------------------------------------------------------


def peek_next_topic(queue_path: Path) -> tuple[str | None, list[str]]:
    """Return the first non-empty line in queue_path and the remaining lines."""
    if not queue_path.is_file():
        return None, []
    lines = queue_path.read_text(encoding="utf-8").splitlines()
    for idx, line in enumerate(lines):
        topic = line.strip()
        if topic:
            remaining = lines[idx + 1 :]
            return topic, remaining
    return None, []


def save_remaining_topics(queue_path: Path, remaining_lines: list[str]) -> None:
    """Persist remaining queue lines back to queue_path."""
    cleaned = [line.rstrip() for line in remaining_lines if line.strip()]
    content = "\n".join(cleaned) + ("\n" if cleaned else "")
    queue_path.write_text(content, encoding="utf-8")


# ---------------------------------------------------------------------------
# Gemini generation (script + metadata + visual prompts/search terms)
# ---------------------------------------------------------------------------


def _strip_code_fence(text: str) -> str:
    t = (text or "").strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z0-9]*\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    return t.strip()


def _clean_narration_script(script: str) -> str:
    """Strip stage directions, markdown, and emojis so edge-tts narrates cleanly."""
    text = (script or "").strip()
    text = text.replace("*", "")
    text = re.sub(r"(?m)^[ \t]{0,3}#{1,6}[ \t]+", "", text)
    text = re.sub(r"\[[^\]]*\]", "", text)
    text = re.sub(r"\([^\)]*\)", "", text)
    text = utils.remove_emoji(text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _normalize_hashtags(raw: Any, required_tags: list[str] | None = None) -> list[str]:
    tags: list[str] = []
    seen: set[str] = set()
    items = raw if isinstance(raw, list) else str(raw or "").split()
    for item in items:
        cleaned = re.sub(r"[^A-Za-z0-9_]", "", str(item).lstrip("#"))
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            tags.append(f"#{cleaned}")
    for req in required_tags or []:
        cleaned = re.sub(r"[^A-Za-z0-9_]", "", req.lstrip("#"))
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            tags.append(f"#{cleaned}")
    return tags[:12]


def _build_gemini_prompt(mode: str, topic: str) -> str:
    if mode == "roblox":
        return f"""
You are a viral Roblox storytelling Reel creator known for dramatic, fast-paced, hilarious "huss huss" Roblox storytime scripts.
Create a complete video package for this topic: "{topic}"

Return ONLY a valid JSON object with these exact keys:
- "script": Spoken narration ONLY (95 to 115 words, ~40 seconds when read aloud). Start with an explosive 1-sentence hook in the first 3 seconds, build chaotic Roblox Brookhaven/Obby drama (mentioning things like "huss huss", Noob/Bacon Hair/Admin twists where natural), and end with a shocking twist or cliffhanger. NO stage directions, NO brackets, NO emojis, NO hashtags.
- "title": Catchy YouTube Shorts / Reels hook title (max 85 characters, include #Shorts).
- "description": Engaging 2-sentence description with a question CTA for comments (no hashtags).
- "hashtags": JSON array of 6-8 hashtags (must include "#Shorts", "#Roblox", "#RobloxStory").
- "visual_prompts": JSON array of exactly 9 detailed, chronological 9:16 vertical scene prompts for AI image generation. Every prompt MUST explicitly describe 3D blocky Roblox-style avatar characters in a colorful Roblox game world (e.g., Brookhaven houses, neon obby, secret vault, dramatic cinematic lighting, 3D game render style, no text or watermarks).

Topic: {topic}
""".strip()

    if mode == "science":
        return f"""
You are an elite science communicator creating viral 30-40 second vertical science Reels/Shorts (like Kurzgesagt / Veritasium Shorts).
Create a complete video package for this topic: "{topic}"

Return ONLY a valid JSON object with these exact keys:
- "script": Spoken narration ONLY (80 to 105 words, ~30-40 seconds when read aloud). Start with a mind-blowing hook question or counter-intuitive fact, explain the core physics/science clearly with a vivid analogy, and end with a memorable takeaway. NO stage directions, NO brackets, NO emojis, NO hashtags.
- "title": Curiosity-driven YouTube Shorts / Reels title (max 85 characters, include #Shorts).
- "description": Engaging 2-sentence summary with a question CTA (no hashtags).
- "hashtags": JSON array of 6-8 hashtags (must include "#Shorts", "#Science", "#Physics").
- "search_terms": JSON array of 8 chronological 1-3 word English stock video search queries for Pexels that visually match the narration from start to finish (concrete subjects like "black hole space", "galaxy stars", "clock gears", "sun solar flare", "physics laboratory").

Topic: {topic}
""".strip()

    # documentary
    return f"""
You are a master YouTube documentary writer and producer (like Lemmino / Vox / NOVA).
Create a complete long-form 3 to 5 minute documentary video package for this topic: "{topic}"

Return ONLY a valid JSON object with these exact keys:
- "script": Spoken narration ONLY (520 to 680 words, ~3.5 to 4.5 minutes when read aloud). Structure it cleanly into 5 flowing narrative paragraphs (Hook, Historical/Scientific Context, Deep Mystery or Mechanism, Turning Point/Discovery, Lasting Legacy). Write crisp, vivid, authoritative narration. NO stage directions, NO scene labels, NO brackets, NO emojis, NO markdown.
- "title": Compelling YouTube documentary title (max 90 characters).
- "description": Detailed 3-4 sentence YouTube documentary description ending with a subscribe CTA (no hashtags).
- "hashtags": JSON array of 6-8 relevant hashtags (must include "#Documentary").
- "search_terms": JSON array of 14 chronological 1-3 word English stock video search queries for Pexels that follow the documentary's timeline (concrete visual subjects).
- "visual_prompts": JSON array of 6 chronological cinematic 16:9 documentary illustration prompts (ultra-detailed historical/scientific scenes, moody documentary lighting, photorealistic editorial art, no text or watermarks).

Topic: {topic}
""".strip()


def generate_content_with_gemini(mode: str, topic: str, api_key: str) -> dict[str, Any]:
    """Generate script, metadata, and visual prompts/search terms using Google Gemini."""
    from google import genai
    from google.genai import types

    prompt = _build_gemini_prompt(mode, topic)
    preferred_model = os.environ.get("GEMINI_MODEL", "").strip()
    candidate_models = []
    for m in (preferred_model, "gemini-2.5-flash", "gemini-2.0-flash", "gemini-2.5-pro"):
        if m and m not in candidate_models:
            candidate_models.append(m)

    last_error: Exception | None = None
    raw_text = ""
    with genai.Client(api_key=api_key) as client:
        for model_name in candidate_models:
            try:
                logger.info(f"Calling Gemini model={model_name} for mode={mode}")
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.7,
                        max_output_tokens=8192,
                        response_mime_type="application/json",
                    ),
                )
                raw_text = (response.text or "").strip()
                if raw_text:
                    break
            except Exception as exc:
                last_error = exc
                logger.warning(f"Gemini model {model_name} failed: {exc}")
                time.sleep(2)

    if not raw_text:
        raise RuntimeError(f"All Gemini models failed: {last_error}")

    data = json.loads(_strip_code_fence(raw_text))
    if not isinstance(data, dict):
        raise ValueError("Gemini did not return a JSON object")

    script = _clean_narration_script(str(data.get("script", "")))
    if not script:
        raise ValueError("Gemini returned an empty script")

    required_tags = ["#Shorts"] if mode in ("roblox", "science") else ["#Documentary"]
    hashtags = _normalize_hashtags(data.get("hashtags", []), required_tags=required_tags)

    title = str(data.get("title") or topic).strip()[:100]
    if mode in ("roblox", "science") and "#shorts" not in title.lower():
        suffix = " #Shorts"
        title = title[: 100 - len(suffix)].rstrip() + suffix

    description = str(data.get("description") or topic).strip()
    visual_prompts = [
        str(p).strip() for p in (data.get("visual_prompts") or []) if str(p).strip()
    ]
    search_terms = [
        str(t).strip() for t in (data.get("search_terms") or []) if str(t).strip()
    ]

    return {
        "script": script,
        "title": title,
        "description": description,
        "hashtags": hashtags,
        "visual_prompts": visual_prompts,
        "search_terms": search_terms,
    }


# ---------------------------------------------------------------------------
# Pollinations.ai image fetching + smooth Ken Burns zoom/pan rendering
# ---------------------------------------------------------------------------


def download_pollinations_image(
    prompt: str,
    out_path: Path,
    gen_width: int,
    gen_height: int,
    target_width: int,
    target_height: int,
    seed: int,
) -> bool:
    """Fetch an image from Pollinations.ai and resize/crop to exact target resolution."""
    api_key = os.environ.get("POLLINATIONS_API_KEY", "").strip()
    encoded = quote(prompt, safe="")
    params = {
        "width": gen_width,
        "height": gen_height,
        "model": "flux",
        "nologo": "true",
        "seed": seed,
    }

    endpoints: list[tuple[str, dict[str, str]]] = []
    if api_key:
        endpoints.append(
            (
                f"https://gen.pollinations.ai/image/{encoded}",
                {"Authorization": f"Bearer {api_key}", "User-Agent": HTTP_USER_AGENT},
            )
        )
    endpoints.extend(
        [
            (
                f"https://image.pollinations.ai/prompt/{encoded}",
                {"User-Agent": HTTP_USER_AGENT},
            ),
            (
                f"https://gen.pollinations.ai/image/{encoded}",
                {"User-Agent": HTTP_USER_AGENT},
            ),
        ]
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp")

    for attempt in range(3):
        for url, headers in endpoints:
            try:
                resp = requests.get(url, params=params, headers=headers, timeout=(15, 90))
                content_type = resp.headers.get("Content-Type", "")
                if resp.status_code != 200 or not content_type.startswith("image/"):
                    logger.debug(
                        f"Pollinations non-image response ({resp.status_code}, {content_type}) from {url[:60]}"
                    )
                    continue
                tmp_path.write_bytes(resp.content)
                with Image.open(tmp_path) as img:
                    img.verify()
                with Image.open(tmp_path) as img:
                    rgb = img.convert("RGB")
                    src_w, src_h = rgb.size
                    scale = max(target_width / src_w, target_height / src_h)
                    resized_w = max(target_width, int(round(src_w * scale)))
                    resized_h = max(target_height, int(round(src_h * scale)))
                    rgb = rgb.resize((resized_w, resized_h), Image.Resampling.LANCZOS)
                    left = (resized_w - target_width) // 2
                    top = (resized_h - target_height) // 2
                    cropped = rgb.crop((left, top, left + target_width, top + target_height))
                    cropped.save(out_path, format="PNG")
                tmp_path.unlink(missing_ok=True)
                return True
            except Exception as exc:
                logger.warning(f"Pollinations fetch attempt {attempt + 1} failed: {exc}")
                tmp_path.unlink(missing_ok=True)
        time.sleep(2 * (attempt + 1))

    return False


def render_zoom_pan_clip(
    image_path: Path,
    output_mp4: Path,
    target_width: int,
    target_height: int,
    duration: float,
    motion_index: int,
) -> Path:
    """
    Render a jitter-free smooth Ken Burns zoom/pan MP4 clip from a still image
    using sub-pixel BICUBIC affine interpolation.
    """
    from moviepy import VideoClip

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as img:
        base = img.convert("RGB")
        if base.size != (target_width, target_height):
            base = base.resize((target_width, target_height), Image.Resampling.LANCZOS)

    cx = target_width / 2.0
    cy = target_height / 2.0
    max_pan_x = target_width * 0.045
    max_pan_y = target_height * 0.035

    preset = motion_index % 4

    def make_frame(t: float) -> np.ndarray:
        p = min(max(t, 0.0), duration) / duration
        # Smooth ease-in-out curve
        ease = p * p * (3.0 - 2.0 * p)

        if preset == 0:
            # Zoom in + gentle pan right/up
            scale = 1.0 + 0.14 * ease
            dx = max_pan_x * (ease - 0.5)
            dy = -max_pan_y * (ease - 0.5)
        elif preset == 1:
            # Zoom out + gentle pan left/down
            scale = 1.14 - 0.14 * ease
            dx = -max_pan_x * (ease - 0.5)
            dy = max_pan_y * (ease - 0.5)
        elif preset == 2:
            # Pan left-to-right at 1.12x zoom
            scale = 1.12
            dx = max_pan_x * (2.0 * ease - 1.0)
            dy = 0.0
        else:
            # Pan right-to-left at 1.12x zoom
            scale = 1.12
            dx = -max_pan_x * (2.0 * ease - 1.0)
            dy = 0.0

        # Clamp translation so the zoomed image never exposes black borders
        avail_x = max(0.0, (cx * scale - cx) / scale)
        avail_y = max(0.0, (cy * scale - cy) / scale)
        shift_x = max(-avail_x, min(avail_x, dx / scale))
        shift_y = max(-avail_y, min(avail_y, dy / scale))

        coeffs = (
            1.0 / scale, 0.0, cx - (cx / scale) + shift_x,
            0.0, 1.0 / scale, cy - (cy / scale) + shift_y,
        )
        warped = base.transform(
            (target_width, target_height),
            Image.Transform.AFFINE,
            coeffs,
            resample=Image.Resampling.BICUBIC,
        )
        return np.asarray(warped)

    clip = VideoClip(make_frame, duration=duration)
    try:
        clip.write_videofile(
            str(output_mp4),
            fps=30,
            codec="libx264",
            audio=False,
            logger=None,
            ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        )
    finally:
        clip.close()
    return output_mp4


def _build_pollinations_clips(
    task_id: str,
    prompts: list[str],
    gen_size: tuple[int, int],
    target_size: tuple[int, int],
    clip_duration: int,
    min_total_duration: float,
) -> list[MaterialInfo]:
    """Generate Pollinations.ai images and render them into local zoom/pan clips."""
    local_dir = Path(utils.storage_dir("local_videos", create=True)) / task_id
    local_dir.mkdir(parents=True, exist_ok=True)

    materials_list: list[MaterialInfo] = []
    if not prompts:
        return materials_list

    needed_clips = max(len(prompts), int(np.ceil(min_total_duration / clip_duration)) + 1)
    base_seed = int(time.time()) % 100000

    for idx in range(needed_clips):
        prompt = prompts[idx % len(prompts)]
        img_path = local_dir / f"scene_{idx:03d}.png"
        mp4_path = local_dir / f"scene_{idx:03d}.mp4"
        ok = download_pollinations_image(
            prompt=prompt,
            out_path=img_path,
            gen_width=gen_size[0],
            gen_height=gen_size[1],
            target_width=target_size[0],
            target_height=target_size[1],
            seed=base_seed + idx * 17,
        )
        if not ok:
            logger.warning(f"Skipping failed Pollinations image {idx + 1}/{needed_clips}")
            continue

        render_zoom_pan_clip(
            image_path=img_path,
            output_mp4=mp4_path,
            target_width=target_size[0],
            target_height=target_size[1],
            duration=float(clip_duration),
            motion_index=idx,
        )
        materials_list.append(MaterialInfo(provider="local", url=f"{task_id}/{mp4_path.name}"))
        img_path.unlink(missing_ok=True)
        if len(materials_list) * clip_duration >= min_total_duration:
            break

    return materials_list


def _build_local_image_clips(
    task_id: str,
    image_paths: list[Path],
    target_size: tuple[int, int],
    clip_duration: int,
    min_total_duration: float,
) -> list[MaterialInfo]:
    """Normalize local scene images to target_size and render smooth Ken Burns zoom/pan clips."""
    local_dir = Path(utils.storage_dir("local_videos", create=True)) / task_id
    local_dir.mkdir(parents=True, exist_ok=True)

    materials_list: list[MaterialInfo] = []
    if not image_paths:
        return materials_list

    target_w, target_h = target_size
    needed_clips = max(len(image_paths), int(np.ceil(min_total_duration / clip_duration)) + 1)

    for idx in range(needed_clips):
        src_path = image_paths[idx % len(image_paths)]
        norm_path = local_dir / f"norm_{idx:03d}.png"
        mp4_path = local_dir / f"scene_{idx:03d}.mp4"

        with Image.open(src_path) as img:
            rgb = img.convert("RGB")
            src_w, src_h = rgb.size
            scale = max(target_w / src_w, target_h / src_h)
            resized_w = max(target_w, int(round(src_w * scale)))
            resized_h = max(target_h, int(round(src_h * scale)))
            rgb = rgb.resize((resized_w, resized_h), Image.Resampling.LANCZOS)
            left = (resized_w - target_w) // 2
            top = (resized_h - target_h) // 2
            cropped = rgb.crop((left, top, left + target_w, top + target_h))
            cropped.save(norm_path, format="PNG")

        render_zoom_pan_clip(
            image_path=norm_path,
            output_mp4=mp4_path,
            target_width=target_w,
            target_height=target_h,
            duration=float(clip_duration),
            motion_index=idx,
        )
        materials_list.append(MaterialInfo(provider="local", url=f"{task_id}/{mp4_path.name}"))
        norm_path.unlink(missing_ok=True)
        if idx + 1 >= len(image_paths) and len(materials_list) * clip_duration >= min_total_duration:
            break

    return materials_list


def load_story_bundle(bundle_path: Path) -> tuple[dict[str, Any], str | None, str | None]:
    """Load a pre-built story.json bundle and local scene images."""
    resolved = bundle_path if bundle_path.is_absolute() else (REPO_ROOT / bundle_path)
    json_path = resolved / "story.json" if resolved.is_dir() else resolved
    if not json_path.is_file():
        raise FileNotFoundError(f"Story bundle file not found: {json_path}")

    data = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Story bundle must be a JSON object: {json_path}")

    bundle_mode = str(data.get("mode") or "").strip().lower() or None
    bundle_topic = str(data.get("topic") or "").strip() or None
    script = _clean_narration_script(str(data.get("script") or ""))
    if not script:
        raise ValueError(f"Story bundle has an empty script: {json_path}")

    mode_for_tags = bundle_mode or "roblox"
    required_tags = ["#Shorts"] if mode_for_tags in ("roblox", "science") else ["#Documentary"]
    hashtags = _normalize_hashtags(data.get("hashtags", []), required_tags=required_tags)

    title = str(data.get("title") or bundle_topic or json_path.parent.name).strip()[:100]
    if mode_for_tags in ("roblox", "science") and "#shorts" not in title.lower():
        suffix = " #Shorts"
        title = title[: 100 - len(suffix)].rstrip() + suffix

    description = str(data.get("description") or bundle_topic or title).strip()
    scenes_rel = str(data.get("scenes_dir") or "scenes").strip()
    scenes_dir = Path(scenes_rel)
    if not scenes_dir.is_absolute():
        scenes_dir = json_path.parent / scenes_dir

    scene_images: list[Path] = []
    if scenes_dir.is_dir():
        allowed_exts = {".png", ".jpg", ".jpeg", ".webp"}
        scene_images = sorted(
            p for p in scenes_dir.iterdir() if p.is_file() and p.suffix.lower() in allowed_exts
        )

    visual_prompts = [
        str(p).strip() for p in (data.get("visual_prompts") or []) if str(p).strip()
    ]
    search_terms = [
        str(t).strip() for t in (data.get("search_terms") or []) if str(t).strip()
    ]

    generated: dict[str, Any] = {
        "script": script,
        "title": title,
        "description": description,
        "hashtags": hashtags,
        "visual_prompts": visual_prompts,
        "search_terms": search_terms,
        "scene_images": scene_images,
    }
    if data.get("voice_name"):
        generated["voice_name"] = str(data["voice_name"]).strip()
    if data.get("voice_rate") is not None:
        generated["voice_rate"] = float(data["voice_rate"])

    return generated, bundle_mode, bundle_topic


# ---------------------------------------------------------------------------
# Auto-uploaders (YouTube Data API v3 + Instagram Graph API)
# ---------------------------------------------------------------------------


def upload_to_youtube(
    video_path: Path,
    mode: str,
    title: str,
    description: str,
    hashtags: list[str],
) -> dict[str, Any]:
    """Upload MP4 to YouTube via OAuth2 refresh token + resumable upload."""
    client_id = os.environ.get("YOUTUBE_CLIENT_ID", "").strip()
    client_secret = os.environ.get("YOUTUBE_CLIENT_SECRET", "").strip()
    refresh_token = os.environ.get("YOUTUBE_REFRESH_TOKEN", "").strip()

    if not (client_id and client_secret and refresh_token):
        logger.info("YouTube secrets not set; skipping YouTube upload.")
        return {"status": "skipped", "reason": "missing credentials"}

    privacy = os.environ.get("YOUTUBE_PRIVACY_STATUS", "unlisted").strip().lower()
    if privacy not in {"public", "unlisted", "private"}:
        privacy = "unlisted"

    token_resp = requests.post(
        "https://oauth2.googleapis.com/token",
        data={
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        },
        timeout=30,
    )
    if token_resp.status_code != 200:
        raise RuntimeError(
            f"YouTube OAuth token refresh failed ({token_resp.status_code}): {token_resp.text}"
        )
    access_token = token_resp.json()["access_token"]

    tag_line = " ".join(hashtags)
    full_description = f"{description}\n\n{tag_line}".strip()[:5000]
    tags = [h.lstrip("#") for h in hashtags][:15]

    metadata = {
        "snippet": {
            "title": title[:100],
            "description": full_description,
            "tags": tags,
            "categoryId": YOUTUBE_CATEGORIES.get(mode, "22"),
        },
        "status": {
            "privacyStatus": privacy,
            "selfDeclaredMadeForKids": False,
        },
    }

    file_size = video_path.stat().st_size
    init_resp = requests.post(
        "https://www.googleapis.com/upload/youtube/v3/videos"
        "?uploadType=resumable&part=snippet,status",
        headers={
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Length": str(file_size),
            "X-Upload-Content-Type": "video/mp4",
        },
        json=metadata,
        timeout=30,
    )
    if init_resp.status_code not in (200, 201):
        raise RuntimeError(
            f"YouTube resumable upload init failed ({init_resp.status_code}): {init_resp.text}"
        )

    upload_url = init_resp.headers["Location"]
    chunk_size = 8 * 1024 * 1024  # 8 MB chunks
    video_data: dict[str, Any] = {}

    with video_path.open("rb") as f:
        offset = 0
        while offset < file_size:
            chunk = f.read(chunk_size)
            end = offset + len(chunk) - 1
            headers = {
                "Content-Length": str(len(chunk)),
                "Content-Range": f"bytes {offset}-{end}/{file_size}",
                "Content-Type": "video/mp4",
            }
            put_resp = requests.put(upload_url, headers=headers, data=chunk, timeout=180)
            if put_resp.status_code in (200, 201):
                video_data = put_resp.json()
                break
            if put_resp.status_code != 308:
                raise RuntimeError(
                    f"YouTube chunk upload failed ({put_resp.status_code}): {put_resp.text}"
                )
            offset = end + 1

    video_id = video_data.get("id", "")
    url = f"https://youtu.be/{video_id}" if video_id else ""
    logger.success(f"Uploaded to YouTube ({privacy}): {url}")
    return {"status": "uploaded", "video_id": video_id, "url": url, "privacy": privacy}


def _upload_temp_public_video(video_path: Path) -> str:
    """
    Fallback for Instagram Login apps when Graph API requires a public video_url
    instead of upload_type=resumable. Uses an ephemeral 1-hour host.
    """
    with video_path.open("rb") as f:
        try:
            resp = requests.post(
                "https://litterbox.catbox.moe/resources/internals/api.php",
                data={"reqtype": "fileupload", "time": "1h"},
                files={"fileToUpload": (video_path.name, f, "video/mp4")},
                timeout=120,
            )
            if resp.status_code == 200 and resp.text.strip().startswith("https://"):
                return resp.text.strip()
        except Exception as exc:
            logger.warning(f"litterbox temp upload failed: {exc}")

    with video_path.open("rb") as f:
        resp = requests.post(
            "https://tmpfiles.org/api/v1/upload",
            files={"file": (video_path.name, f, "video/mp4")},
            timeout=120,
        )
        if resp.status_code == 200:
            raw_url = resp.json().get("data", {}).get("url", "")
            if raw_url.startswith("https://tmpfiles.org/"):
                return raw_url.replace("https://tmpfiles.org/", "https://tmpfiles.org/dl/", 1)
    raise RuntimeError("Could not obtain temporary public URL for Instagram video_url fallback")


def upload_to_instagram(
    video_path: Path,
    mode: str,
    title: str,
    description: str,
    hashtags: list[str],
) -> dict[str, Any]:
    """Upload vertical Reel to Instagram Graph API (roblox and science modes only)."""
    if mode not in ("roblox", "science"):
        return {"status": "skipped", "reason": f"mode {mode} is not an Instagram Reel"}

    ig_user_id = os.environ.get("IG_USER_ID", "").strip()
    ig_token = os.environ.get("IG_ACCESS_TOKEN", "").strip()
    if not (ig_user_id and ig_token):
        logger.info("Instagram secrets not set; skipping Instagram upload.")
        return {"status": "skipped", "reason": "missing credentials"}

    base_url = os.environ.get("IG_GRAPH_BASE_URL", "https://graph.instagram.com/v22.0").rstrip("/")
    caption = f"{title}\n\n{description}\n\n{' '.join(hashtags)}".strip()[:2200]
    media_endpoint = f"{base_url}/{ig_user_id}/media"

    # Attempt 1: Resumable upload (supported by Facebook Login & newer Graph versions)
    container_id = ""
    init_resp = requests.post(
        media_endpoint,
        data={
            "access_token": ig_token,
            "upload_type": "resumable",
            "media_type": "REELS",
            "caption": caption,
        },
        timeout=30,
    )
    init_json = init_resp.json() if init_resp.content else {}

    if init_resp.status_code == 200 and "id" in init_json and "uri" in init_json:
        container_id = init_json["id"]
        upload_uri = init_json["uri"]
        file_size = video_path.stat().st_size
        with video_path.open("rb") as f:
            video_bytes = f.read()
        up_resp = requests.post(
            upload_uri,
            headers={
                "Authorization": f"OAuth {ig_token}",
                "file_size": str(file_size),
                "offset": "0",
                "Content-Type": "application/octet-stream",
            },
            data=video_bytes,
            timeout=180,
        )
        if up_resp.status_code != 200:
            raise RuntimeError(
                f"Instagram rupload binary transfer failed ({up_resp.status_code}): {up_resp.text}"
            )
    else:
        # Attempt 2: Standard video_url flow (commonly required for graph.instagram.com Instagram Login)
        logger.info(
            "Instagram resumable init not accepted "
            f"({init_resp.status_code}: {init_json}); falling back to video_url flow."
        )
        public_url = os.environ.get("IG_VIDEO_PUBLIC_URL", "").strip() or _upload_temp_public_video(
            video_path
        )
        url_resp = requests.post(
            media_endpoint,
            data={
                "access_token": ig_token,
                "media_type": "REELS",
                "video_url": public_url,
                "caption": caption,
            },
            timeout=30,
        )
        url_json = url_resp.json() if url_resp.content else {}
        if url_resp.status_code != 200 or "id" not in url_json:
            raise RuntimeError(
                f"Instagram container creation failed ({url_resp.status_code}): {url_json}"
            )
        container_id = url_json["id"]

    # Poll until Meta finishes processing the video container
    status_url = f"{base_url}/{container_id}"
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        st_resp = requests.get(
            status_url,
            params={"fields": "status_code,status", "access_token": ig_token},
            timeout=30,
        )
        st_json = st_resp.json() if st_resp.content else {}
        status_code = st_json.get("status_code")
        if status_code == "FINISHED":
            break
        if status_code in ("ERROR", "EXPIRED"):
            raise RuntimeError(f"Instagram container processing failed: {st_json}")
        time.sleep(5)
    else:
        raise TimeoutError(f"Instagram container {container_id} did not finish within 300s")

    # Publish the Reel
    pub_resp = requests.post(
        f"{base_url}/{ig_user_id}/media_publish",
        data={"creation_id": container_id, "access_token": ig_token},
        timeout=30,
    )
    pub_json = pub_resp.json() if pub_resp.content else {}
    if pub_resp.status_code != 200 or "id" not in pub_json:
        raise RuntimeError(f"Instagram media_publish failed ({pub_resp.status_code}): {pub_json}")

    media_id = pub_json["id"]
    logger.success(f"Published Instagram Reel: media_id={media_id}")
    return {"status": "uploaded", "media_id": media_id, "container_id": container_id}


# ---------------------------------------------------------------------------
# Main pipeline orchestration
# ---------------------------------------------------------------------------


def _configure_runtime(*, require_gemini: bool = True) -> tuple[str, str]:
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if require_gemini and not gemini_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is required")

    pexels_key = os.environ.get("PEXELS_API_KEY", "").strip()
    if gemini_key:
        config.app["llm_provider"] = "gemini"
        config.app["gemini_api_key"] = gemini_key
        config.app["gemini_model_name"] = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()
    config.app["subtitle_provider"] = "edge"
    if pexels_key:
        config.app["pexels_api_keys"] = [k.strip() for k in pexels_key.split(",") if k.strip()]

    return gemini_key, pexels_key


def _prepare_materials_and_params(
    mode: str,
    topic: str,
    generated: dict[str, Any],
    task_id: str,
    pexels_key: str,
) -> VideoParams:
    default_voice_name, default_voice_rate = DEFAULT_VOICES[mode]
    voice_name = str(generated.get("voice_name") or default_voice_name)
    voice_rate = float(generated.get("voice_rate") or default_voice_rate)
    script = generated["script"]
    cpu_threads = max(2, min(4, os.cpu_count() or 2))

    if mode == "roblox":
        scene_images: list[Path] = list(generated.get("scene_images") or [])
        est_duration = max(50.0, len(script.split()) / 2.0 + 6.0)
        if scene_images:
            local_materials = _build_local_image_clips(
                task_id=task_id,
                image_paths=scene_images,
                target_size=(1080, 1920),
                clip_duration=5,
                min_total_duration=est_duration,
            )
        else:
            prompts = generated["visual_prompts"] or [
                f"3D blocky Roblox character dramatic scene, {topic}, vibrant cinematic game render"
            ]
            local_materials = _build_pollinations_clips(
                task_id=task_id,
                prompts=prompts,
                gen_size=(768, 1344),
                target_size=(1080, 1920),
                clip_duration=5,
                min_total_duration=est_duration,
            )
        video_source = "local"
        video_terms = None
        if not local_materials:
            if not pexels_key:
                raise RuntimeError(
                    "Pollinations.ai failed to generate Roblox scenes and PEXELS_API_KEY is not set."
                )
            logger.warning("Pollinations.ai unavailable; falling back to Pexels for roblox mode.")
            video_source = "pexels"
            video_terms = ["gaming neon", "city night", "mystery door", "futuristic room"]
            local_materials = None

        return VideoParams(
            video_subject=topic,
            video_script=script,
            video_terms=video_terms,
            video_aspect=VideoAspect.portrait,
            video_fit_mode=VideoFitMode.cover,
            image_motion=ImageMotion.zoom,
            video_concat_mode=VideoConcatMode.sequential,
            video_transition_mode=VideoTransitionMode.fade_in,
            video_clip_duration=5,
            video_source=video_source,
            video_materials=local_materials,
            video_language="en-US",
            voice_name=voice_name,
            voice_rate=voice_rate,
            voice_volume=1.0,
            bgm_type="random",
            bgm_volume=0.14,
            subtitle_enabled=True,
            subtitle_position="two_thirds_bottom",
            subtitle_display_mode="word_by_word",
            subtitle_animation="pop_spring",
            font_name="BeVietnamPro-Bold.ttf",
            text_fore_color="#FFE600",
            stroke_color="#000000",
            stroke_width=4.0,
            font_size=76,
            match_materials_to_script=True,
            n_threads=cpu_threads,
        )

    if mode == "science":
        if not pexels_key:
            raise RuntimeError("PEXELS_API_KEY is required for science mode")
        search_terms = generated["search_terms"] or [topic, "space stars", "science laboratory"]
        return VideoParams(
            video_subject=topic,
            video_script=script,
            video_terms=search_terms,
            video_aspect=VideoAspect.portrait,
            video_fit_mode=VideoFitMode.cover,
            video_concat_mode=VideoConcatMode.sequential,
            video_transition_mode=VideoTransitionMode.fade_in,
            video_clip_duration=4,
            video_source="pexels",
            video_language="en-US",
            voice_name=voice_name,
            voice_rate=voice_rate,
            voice_volume=1.0,
            bgm_type="random",
            bgm_volume=0.12,
            subtitle_enabled=True,
            subtitle_position="two_thirds_bottom",
            subtitle_display_mode="word_by_word",
            subtitle_animation="pop_spring",
            font_name="BeVietnamPro-Bold.ttf",
            text_fore_color="#FFFFFF",
            stroke_color="#000000",
            stroke_width=4.0,
            font_size=74,
            match_materials_to_script=True,
            n_threads=cpu_threads,
        )

    # documentary (16:9 horizontal, 3-5 minutes)
    search_terms = generated["search_terms"] or [topic, "ancient ruins", "ocean waves", "earth space"]
    visual_prompts = generated["visual_prompts"] or [f"Cinematic documentary scene of {topic}"]
    est_duration = max(220.0, len(script.split()) / 2.0 + 20.0)
    clip_duration = 8

    local_dir = Path(utils.storage_dir("local_videos", create=True)) / task_id
    local_dir.mkdir(parents=True, exist_ok=True)
    combined_materials: list[MaterialInfo] = []

    if pexels_key:
        pexels_files = material.download_videos(
            task_id=task_id,
            search_terms=search_terms,
            source="pexels",
            video_aspect=VideoAspect.landscape,
            video_concat_mode=VideoConcatMode.sequential,
            audio_duration=est_duration,
            max_clip_duration=clip_duration,
            match_script_order=True,
        )
        # Generate up to 4 bespoke 16:9 Pollinations illustrations to interleave with stock clips
        ai_materials = _build_pollinations_clips(
            task_id=task_id,
            prompts=visual_prompts[:4],
            gen_size=(1280, 720),
            target_size=(1920, 1080),
            clip_duration=clip_duration,
            min_total_duration=clip_duration * 4,
        )
        pexels_materials: list[MaterialInfo] = []
        for idx, src in enumerate(pexels_files):
            src_path = Path(src)
            if src_path.is_file():
                dst = local_dir / f"pexels_{idx:03d}{src_path.suffix}"
                shutil.copy2(src_path, dst)
                pexels_materials.append(MaterialInfo(provider="local", url=f"{task_id}/{dst.name}"))

        # Interleave 1 AI illustration every ~3 stock clips when both exist
        ai_iter = iter(ai_materials)
        for idx, pm in enumerate(pexels_materials):
            if idx % 3 == 0:
                ai_clip = next(ai_iter, None)
                if ai_clip is not None:
                    combined_materials.append(ai_clip)
            combined_materials.append(pm)
        combined_materials.extend(ai_iter)
    else:
        combined_materials = _build_pollinations_clips(
            task_id=task_id,
            prompts=visual_prompts,
            gen_size=(1280, 720),
            target_size=(1920, 1080),
            clip_duration=clip_duration,
            min_total_duration=est_duration,
        )

    if not combined_materials:
        raise RuntimeError(
            "Failed to gather documentary visuals (provide PEXELS_API_KEY and/or working Pollinations access)."
        )

    return VideoParams(
        video_subject=topic,
        video_script=script,
        video_aspect=VideoAspect.landscape,
        video_fit_mode=VideoFitMode.cover,
        image_motion=ImageMotion.zoom,
        video_concat_mode=VideoConcatMode.sequential,
        video_transition_mode=VideoTransitionMode.fade_in,
        video_clip_duration=clip_duration,
        video_source="local",
        video_materials=combined_materials,
        video_language="en-US",
        voice_name=voice_name,
        voice_rate=voice_rate,
        voice_volume=1.0,
        bgm_type="random",
        bgm_volume=0.10,
        subtitle_enabled=True,
        subtitle_position="bottom",
        subtitle_display_mode="sentence",
        subtitle_animation="none",
        font_name="BeVietnamPro-Bold.ttf",
        text_fore_color="#FFFFFF",
        stroke_color="#000000",
        stroke_width=3.0,
        font_size=56,
        match_materials_to_script=True,
        n_threads=cpu_threads,
    )


def run_pipeline(
    mode: str | None,
    *,
    topic_override: str | None = None,
    bundle_path: Path | None = None,
    output_dir: Path,
    skip_upload: bool = False,
    keep_topic: bool = False,
) -> int:
    remaining_lines: list[str] = []

    if bundle_path is not None:
        generated, bundle_mode, bundle_topic = load_story_bundle(bundle_path)
        mode = mode or bundle_mode or "roblox"
        if mode not in QUEUE_FILES:
            raise ValueError(f"Unsupported mode in bundle: {mode}")
        topic = (topic_override or bundle_topic or bundle_path.stem).strip()
        logger.info(f"Running mode={mode} from bundle={bundle_path} | topic={topic!r}")
        _, pexels_key = _configure_runtime(require_gemini=False)
    else:
        if not mode:
            raise ValueError("mode is required when --bundle is not provided")
        queue_path = QUEUE_FILES[mode]
        if topic_override:
            topic = topic_override.strip()
        else:
            topic, remaining_lines = peek_next_topic(queue_path)
            if not topic:
                logger.warning(f"Queue file {queue_path.name} is empty; skipping mode={mode}.")
                return 0

        logger.info(f"Running mode={mode} | topic={topic!r}")
        gemini_key, pexels_key = _configure_runtime(require_gemini=True)
        generated = generate_content_with_gemini(mode=mode, topic=topic, api_key=gemini_key)

    task_id = utils.get_uuid()
    local_task_dir = Path(utils.storage_dir("local_videos", create=True)) / task_id

    try:
        params = _prepare_materials_and_params(
            mode=mode,
            topic=topic,
            generated=generated,
            task_id=task_id,
            pexels_key=pexels_key,
        )
        result = tm.start(
            task_id=task_id,
            params=params,
            stop_at="video",
            allow_server_file_input=True,
        )
    finally:
        shutil.rmtree(local_task_dir, ignore_errors=True)

    videos = (result or {}).get("videos") or []
    if not videos or not Path(videos[0]).is_file():
        error_msg = (result or {}).get("error") or "MoneyPrinterTurbo task produced no video"
        raise RuntimeError(f"Video generation failed for mode={mode}: {error_msg}")

    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", topic.lower()).strip("_")[:40] or "video"
    final_mp4 = output_dir / f"{mode}_{timestamp}_{slug}.mp4"
    shutil.copy2(videos[0], final_mp4)
    logger.success(f"Final video saved: {final_mp4}")

    # Only dequeue the topic once video rendering succeeds so failed runs don't lose topics
    if bundle_path is None and not topic_override and not keep_topic:
        queue_path = QUEUE_FILES[mode]
        save_remaining_topics(queue_path, remaining_lines)
        logger.info(f"Updated queue {queue_path.name}; remaining={len([l for l in remaining_lines if l.strip()])}")

    upload_results: dict[str, Any] = {}
    if skip_upload:
        upload_results["youtube"] = {"status": "skipped", "reason": "--skip-upload"}
        upload_results["instagram"] = {"status": "skipped", "reason": "--skip-upload"}
    else:
        try:
            upload_results["youtube"] = upload_to_youtube(
                video_path=final_mp4,
                mode=mode,
                title=generated["title"],
                description=generated["description"],
                hashtags=generated["hashtags"],
            )
        except Exception as exc:
            logger.error(f"YouTube upload error (video still saved): {exc}")
            upload_results["youtube"] = {"status": "error", "error": str(exc)}

        try:
            upload_results["instagram"] = upload_to_instagram(
                video_path=final_mp4,
                mode=mode,
                title=generated["title"],
                description=generated["description"],
                hashtags=generated["hashtags"],
            )
        except Exception as exc:
            logger.error(f"Instagram upload error (video still saved): {exc}")
            upload_results["instagram"] = {"status": "error", "error": str(exc)}

    duration = voice_service.get_audio_duration(str((result or {}).get("audio_file") or ""))
    task_dir_path = Path(utils.task_dir(task_id))
    shutil.rmtree(task_dir_path, ignore_errors=True)
    meta_path = final_mp4.with_suffix(".json")
    meta_payload = {
        "mode": mode,
        "topic": topic,
        "title": generated["title"],
        "description": generated["description"],
        "hashtags": generated["hashtags"],
        "script": generated["script"],
        "audio_duration_seconds": duration,
        "video_file": str(final_mp4),
        "uploads": upload_results,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"Saved metadata: {meta_path}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated headless faceless video generator & uploader."
    )
    parser.add_argument(
        "mode_pos",
        nargs="?",
        choices=tuple(QUEUE_FILES.keys()),
        help="Video mode (roblox, science, or documentary)",
    )
    parser.add_argument(
        "--mode",
        dest="mode_flag",
        choices=tuple(QUEUE_FILES.keys()),
        help="Video mode (roblox, science, or documentary)",
    )
    parser.add_argument(
        "--topic",
        default=None,
        help="Optional topic override (does not modify the queue .txt file).",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        default=None,
        help="Optional pre-built story bundle directory or story.json path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs",
        help="Directory where final MP4 and JSON metadata are saved.",
    )
    parser.add_argument(
        "--skip-upload",
        action="store_true",
        help="Generate the video without uploading to YouTube or Instagram.",
    )
    parser.add_argument(
        "--keep-topic",
        action="store_true",
        help="Do not remove the processed topic from the queue .txt file.",
    )
    args = parser.parse_args(argv)
    mode = args.mode_flag or args.mode_pos
    if not mode and not args.bundle:
        parser.error("Please specify a mode (roblox, science, or documentary) or --bundle")
    args.mode = mode
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return run_pipeline(
        mode=args.mode,
        topic_override=args.topic,
        bundle_path=args.bundle,
        output_dir=args.output_dir,
        skip_upload=args.skip_upload,
        keep_topic=args.keep_topic,
    )


if __name__ == "__main__":
    raise SystemExit(main())
