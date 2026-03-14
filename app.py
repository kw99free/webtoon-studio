"""
Webtoon Studio - AI Scene Generator Backend
Uses Stable Diffusion via Hugging Face for webtoon-style image generation.
Supports character training (LoRA/Textual Inversion) for consistent characters.
"""

import os
import sys
import json
import base64
import uuid
import shutil
import logging
from pathlib import Path
from datetime import datetime
from io import BytesIO

from flask import Flask, request, jsonify, send_from_directory, send_file
from PIL import Image, ImageFilter, ImageEnhance, ImageOps
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200MB for local imports

BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

for d in [UPLOAD_DIR, OUTPUT_DIR, MODELS_DIR, DATA_DIR,
          UPLOAD_DIR / "characters", UPLOAD_DIR / "backgrounds", UPLOAD_DIR / "items"]:
    d.mkdir(parents=True, exist_ok=True)

CHARACTERS_FILE = DATA_DIR / "characters.json"
PROJECTS_FILE = DATA_DIR / "projects.json"
SETTINGS_FILE = DATA_DIR / "settings.json"

# Model manager
try:
    from model_manager import ModelManager
    model_mgr = ModelManager(MODELS_DIR, DATA_DIR)
    logger.info("Model manager initialized.")
except ImportError:
    model_mgr = None
    logger.warning("model_manager.py not found — model management disabled.")
except Exception as e:
    model_mgr = None
    logger.error(f"ModelManager failed to initialize: {e}")

# Training engine
try:
    from training_engine import TrainingEngine, TrainingConfig, CONCEPT_CONFIGS
    training_engine = TrainingEngine(BASE_DIR, DATA_DIR)
    logger.info("Training engine initialized.")
except ImportError:
    training_engine = None
    CONCEPT_CONFIGS = {}
    logger.warning("training_engine.py not found — training disabled.")
except Exception as e:
    training_engine = None
    CONCEPT_CONFIGS = {}
    logger.error(f"TrainingEngine failed to initialize: {e}")

def load_json(path, default=None):
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return default if default is not None else {}

def save_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)

def img_to_b64(img: Image.Image, fmt: str = "PNG") -> str:
    """Encode a PIL image to a base64 string (no data-URL prefix)."""
    buf = BytesIO()
    img.save(buf, format=fmt)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def b64_to_img(b64: str) -> Image.Image:
    """Decode a base64 string (with or without data-URL prefix) to a PIL image."""
    if not b64:
        raise ValueError("Empty image data")
    # Strip data-URL prefix if present  e.g. "data:image/png;base64,iVBOR..."
    raw = b64.split(",")[-1].strip()
    if not raw:
        raise ValueError("Empty base64 payload after stripping data-URL prefix")
    # Sanity check — a real base64 string won't start with / or http
    if raw.startswith("/") or raw.startswith("http") or raw.startswith("blob"):
        raise ValueError(
            f"Received a URL instead of base64 image data: {raw[:60]}... "
            "The frontend should convert images to data-URLs before sending."
        )
    # Fix missing base64 padding (length must be multiple of 4)
    raw += "=" * (-len(raw) % 4)
    try:
        data = base64.b64decode(raw)
    except Exception as e:
        raise ValueError(f"base64 decode failed: {e}  (first 40 chars: {raw[:40]!r})")
    buf = BytesIO(data)
    buf.seek(0)
    return Image.open(buf).copy()  # .copy() detaches from BytesIO so it stays valid

# ─── Webtoon Style Processor ────────────────────────────────────────────────
def apply_webtoon_style(img: Image.Image, intensity: float = 0.85) -> Image.Image:
    """Apply webtoon/manhwa comic style post-processing."""
    img = img.convert("RGB")
    w, h = img.size

    # 1. Enhance contrast for flat comic look
    img = ImageEnhance.Contrast(img).enhance(1.3)
    img = ImageEnhance.Sharpness(img).enhance(1.5)

    # 2. Cel-shading: reduce color palette to flat regions
    arr = np.array(img, dtype=np.float32)

    # Quantize colors to N steps (flat comic shading)
    steps = 6
    arr = (np.floor(arr / (256 / steps)) * (256 / steps)).clip(0, 255)

    # 3. Edge detection for ink outlines
    gray = Image.fromarray(arr.astype(np.uint8)).convert("L")
    edges = gray.filter(ImageFilter.FIND_EDGES)
    edges = ImageEnhance.Contrast(edges).enhance(3.0)
    edges_arr = np.array(edges, dtype=np.float32)

    # Threshold edges
    edge_mask = (edges_arr > 30).astype(np.float32)

    # 4. Compose: darken edges on color image
    color = arr.copy()
    for c in range(3):
        color[:, :, c] = color[:, :, c] * (1 - edge_mask * 0.85)

    # 5. Boost saturation for vibrant manhwa style
    result = Image.fromarray(color.astype(np.uint8))
    result = ImageEnhance.Color(result).enhance(1.4)

    return result


def composite_scene(background: Image.Image,
                    characters: list[tuple[Image.Image, dict]],
                    items: list[tuple[Image.Image, dict]]) -> Image.Image:
    """Composite multiple images into a scene."""
    # Standardize output to webtoon panel aspect ratio (portrait)
    target_w, target_h = 800, 1100
    scene = background.convert("RGBA").resize((target_w, target_h), Image.LANCZOS)

    def paste_element(base, elem_img, cfg):
        elem = elem_img.convert("RGBA")
        scale = cfg.get("scale", 0.4)
        flip = cfg.get("flip", False)
        x_pct = cfg.get("x", 50)
        y_pct = cfg.get("y", 60)

        # Scale element
        max_dim = int(min(target_w, target_h) * scale)
        elem.thumbnail((max_dim, max_dim), Image.LANCZOS)

        if flip:
            elem = ImageOps.mirror(elem)

        # Remove background (simple white/near-white removal for character sprites)
        if cfg.get("remove_bg", True):
            elem = remove_white_bg(elem)

        # Position
        ex = int(target_w * x_pct / 100) - elem.width // 2
        ey = int(target_h * y_pct / 100) - elem.height // 2

        base.paste(elem, (ex, ey), elem)
        return base

    for item_img, item_cfg in items:
        scene = paste_element(scene, item_img, item_cfg)

    for char_img, char_cfg in characters:
        scene = paste_element(scene, char_img, char_cfg)

    return scene.convert("RGB")


def remove_white_bg(img: Image.Image, threshold: int = 240) -> Image.Image:
    """Simple white background removal using alpha masking."""
    img = img.convert("RGBA")
    data = np.array(img)
    r, g, b, a = data[:,:,0], data[:,:,1], data[:,:,2], data[:,:,3]
    white_mask = (r > threshold) & (g > threshold) & (b > threshold)
    data[:,:,3] = np.where(white_mask, 0, a)
    return Image.fromarray(data)


# ─── Hugging Face / Stable Diffusion Integration ──────────────────────────
_pipe = None
_pipe_model_id = None

def get_settings():
    return load_json(SETTINGS_FILE, {
        "hf_token": "",
        "model_id": "Linaqruf/anything-v3-1",
        "use_gpu": True,
        "default_steps": 25,
        "default_guidance": 7.5,
        "webtoon_style_suffix": ", webtoon style, manhwa, Korean comic, cel shaded, clean lines, vibrant colors, flat shading, graphic novel",
        "default_negative": "realistic photo, 3d render, blurry, ugly, distorted, watermark, text, signature, bad anatomy, bad hands, extra limbs, low quality, jpeg artifacts, cropped"
    })


def get_pipeline(model_id_override: str | None = None):
    """
    Load and cache the SD pipeline. Only uses locally downloaded models.
    Never makes network calls. Returns None if no local model is ready.
    """
    global _pipe, _pipe_model_id
    settings = get_settings()
    model_id = model_id_override or settings.get("model_id", "")

    if _pipe is not None and _pipe_model_id == model_id:
        return _pipe

    try:
        import torch
        use_gpu = settings.get("use_gpu", True)

        # Resolve model_id → local path via registry
        local_path = None
        if model_mgr:
            entry = model_mgr.get_model_entry(model_id)
            if entry and entry.get("status") == "ready":
                lp = entry.get("local_path", "")
                if lp and Path(lp).exists():
                    local_path = lp

        # Also accept if model_id itself is already an existing local path
        if not local_path and model_id and Path(model_id).exists():
            local_path = model_id

        if not local_path:
            logger.warning(
                f"No local model found for '{model_id}'. "
                "Download a model via the Models tab and activate it."
            )
            return None

        device = "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        logger.info(f"Loading pipeline from local path: {local_path} on {device}")

        _pipe = model_mgr.load_pipeline(model_id, use_gpu=use_gpu)
        _pipe_model_id = model_id
        logger.info(f"Pipeline ready. Model: {model_id} | Device: {device} | dtype: {dtype}")
        return _pipe

    except ImportError:
        logger.warning("diffusers/torch not installed — running in demo mode.")
        return None
    except Exception as e:
        logger.exception(f"Failed to load pipeline for '{model_id}'")
        return None


# ─── Sampler registry ───────────────────────────────────────────────────────
# Maps ComfyUI/A1111-style names → diffusers scheduler classes + kwargs
SAMPLERS = {
    # name                   : (class_name, extra_kwargs)
    "euler":                   ("EulerDiscreteScheduler",          {}),
    "euler_a":                 ("EulerAncestralDiscreteScheduler",  {}),
    "dpm++_2m":                ("DPMSolverMultistepScheduler",      {"algorithm_type": "dpmsolver++"}),
    "dpm++_2m_karras":         ("DPMSolverMultistepScheduler",      {"algorithm_type": "dpmsolver++", "use_karras_sigmas": True}),
    "dpm++_sde":               ("DPMSolverSDEScheduler",            {}),
    "dpm++_sde_karras":        ("DPMSolverSDEScheduler",            {"use_karras_sigmas": True}),
    "dpm++_2s_a":              ("DPMSolverSinglestepScheduler",     {}),
    "dpm++_2s_a_karras":       ("DPMSolverSinglestepScheduler",     {"use_karras_sigmas": True}),
    "lms":                     ("LMSDiscreteScheduler",             {}),
    "lms_karras":              ("LMSDiscreteScheduler",             {"use_karras_sigmas": True}),
    "heun":                    ("HeunDiscreteScheduler",            {}),
    "ddim":                    ("DDIMScheduler",                    {}),
    "ddpm":                    ("DDPMScheduler",                    {}),
    "pndm":                    ("PNDMScheduler",                    {}),
    "unipc":                   ("UniPCMultistepScheduler",          {}),
    "deis":                    ("DEISMultistepScheduler",           {}),
}

def swap_scheduler(pipe, sampler_name: str):
    """Replace pipe.scheduler with the requested sampler, preserving config."""
    if not sampler_name or sampler_name == "default":
        return  # keep whatever the model shipped with

    entry = SAMPLERS.get(sampler_name)
    if entry is None:
        logger.warning(f"Unknown sampler '{sampler_name}' — keeping default")
        return

    class_name, extra_kwargs = entry
    try:
        import diffusers
        SchedulerClass = getattr(diffusers, class_name)
        pipe.scheduler = SchedulerClass.from_config(pipe.scheduler.config, **extra_kwargs)
        logger.info(f"Scheduler swapped to {class_name} ({sampler_name})")
    except Exception as e:
        logger.warning(f"Could not swap scheduler to '{sampler_name}': {e}")


def apply_clip_skip(pipe, clip_skip: int, is_sdxl: bool = False):
    """
    Apply CLIP skip for SD 1.x models by patching the text encoder.
    SDXL handles clip_skip natively via its pipeline call — do nothing here.
    clip_skip=1 = no skip (ComfyUI default).
    clip_skip=2 = second-to-last layer (standard for anime/webtoon SD 1.x models).
    """
    if clip_skip <= 1 or is_sdxl:
        return  # SDXL uses native param; SD 1.x with skip=1 needs no patch

    try:
        # Store original forward so restore_clip can remove the patch cleanly
        if not hasattr(pipe.text_encoder, "_orig_forward"):
            pipe.text_encoder._orig_forward = pipe.text_encoder.forward

        orig_forward = pipe.text_encoder._orig_forward

        def patched_forward(*args, **kwargs):
            kwargs["output_hidden_states"] = True
            out = orig_forward(*args, **kwargs)
            # hidden_states is a tuple: index 0=embed layer, -1=last transformer layer
            # clip_skip=2 → use [-2], i.e. penultimate layer
            hidden = out.hidden_states[-clip_skip]
            hidden = pipe.text_encoder.text_model.final_layer_norm(hidden)
            # Return a real BaseModelOutputWithPooling-compatible object
            # keeping pooler_output and hidden_states intact
            out.last_hidden_state = hidden
            return out

        pipe.text_encoder.forward = patched_forward
        logger.info(f"CLIP skip applied: layer -{clip_skip}")
    except Exception as e:
        logger.warning(f"Could not apply CLIP skip {clip_skip}: {e}")


def restore_clip(pipe):
    """Remove CLIP skip patch from text encoder after generation."""
    try:
        if hasattr(pipe.text_encoder, "_orig_forward"):
            pipe.text_encoder.forward = pipe.text_encoder._orig_forward
            del pipe.text_encoder._orig_forward
    except Exception:
        pass


def generate_with_sd(prompt: str, negative_prompt: str, width: int, height: int,
                     steps: int, guidance: float, seed: int,
                     init_image: Image.Image | None = None,
                     strength: float = 0.75,
                     lora_weights: str | None = None,
                     active_concept_ids: list | None = None,
                     model_id: str | None = None,
                     sampler: str = "default",
                     clip_skip: int = 1) -> Image.Image:
    """Generate image using Stable Diffusion pipeline (local models only)."""
    import torch

    pipe = get_pipeline(model_id)
    if pipe is None:
        logger.warning("No pipeline available — returning placeholder.")
        return generate_placeholder(prompt, width, height)

    settings = get_settings()
    # Use prompt exactly as sent — the frontend appends any style suffix the user wants
    full_prompt = prompt
    base_neg = settings.get("default_negative", "realistic photo, 3d render, blurry, ugly, distorted")
    user_neg = (negative_prompt or "").strip().strip(",").strip()
    full_neg = base_neg + (", " + user_neg if user_neg else "")

    # Apply trained concepts (LoRA / TI) to the pipeline
    if active_concept_ids and training_engine:
        for concept_id in active_concept_ids:
            try:
                trigger = training_engine.apply_concept_to_pipe(pipe, concept_id)
                logger.info(f"Applied concept '{concept_id}' (trigger: {trigger})")
            except Exception as e:
                logger.warning(f"Could not apply concept '{concept_id}': {e}")

    try:
        seed = int(seed)
    except (TypeError, ValueError):
        seed = -1

    device = next(pipe.unet.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed) if seed >= 0 else None

    # Detect arch first — needed before applying clip skip
    arch = getattr(pipe, "_webtoon_arch", None)
    if arch is None:
        try:
            unet_cfg = pipe.unet.config
            arch = "sdxl" if getattr(unet_cfg, "addition_embed_type", None) == "text_time" else "sd"
        except Exception:
            arch = "sd"
    is_sdxl = (arch == "sdxl")
    logger.info(f"Pipeline arch: {arch.upper()}")

    # Apply sampler swap
    # (CLIP skip is handled inside _encode_chunked_sd for SD 1.x, and natively via
    #  the clip_skip param for SDXL — no text encoder patching needed)
    swap_scheduler(pipe, sampler)

    # Log all generation parameters
    # Count tokens for logging — temporarily lift max_length check to avoid warning
    if hasattr(pipe, "tokenizer"):
        _orig_max = pipe.tokenizer.model_max_length
        pipe.tokenizer.model_max_length = 100_000
        n_tokens_pos = len(pipe.tokenizer.encode(full_prompt, add_special_tokens=False))
        n_tokens_neg = len(pipe.tokenizer.encode(full_neg,    add_special_tokens=False))
        pipe.tokenizer.model_max_length = _orig_max
    else:
        n_tokens_pos = n_tokens_neg = "?"
    logger.info(
        f"Generating | model={_pipe_model_id} | arch={arch} | mode={'img2img' if init_image else 'txt2img'} | "
        f"size={width}x{height} | steps={steps} | cfg={guidance} | seed={seed} | "
        f"sampler={sampler} | clip_skip={clip_skip} | "
        f"tokens={n_tokens_pos}pos/{n_tokens_neg}neg\n"
        f"  prompt: {full_prompt[:120]}\n"
        f"  negative: {full_neg[:120]}"
    )

    # ── Chunked CLIP encoding (ComfyUI-style, bypasses 77-token hard cap) ──
    # Both positive AND negative prompts are chunked identically.
    # Chunks of 75 real tokens + BOS + EOS = 77. Embeddings padded to equal chunks.

    def _tokenize_no_limit(tokenizer, text: str) -> list:
        """Encode text to token ids with no length limit."""
        _orig = tokenizer.model_max_length
        tokenizer.model_max_length = 100_000
        ids = tokenizer.encode(text, add_special_tokens=False)
        tokenizer.model_max_length = _orig
        return ids

    def _encode_chunks(ids: list, tokenizer, text_encoder, device, dtype,
                       clip_skip_n: int = 1) -> torch.Tensor:
        """Encode a list of token ids in 75-token chunks. Returns (1, N*77, hidden)."""
        CHUNK = 75
        bos = tokenizer.bos_token_id
        eos = tokenizer.eos_token_id
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos

        chunks = [ids[i:i + CHUNK] for i in range(0, max(len(ids), 1), CHUNK)] if ids else [[]]
        embeddings = []
        for chunk in chunks:
            chunk = (chunk + [pad] * CHUNK)[:CHUNK]
            input_ids = torch.tensor([[bos] + chunk + [eos]], device=device)
            with torch.no_grad():
                out = text_encoder(input_ids, output_hidden_states=True)
                if clip_skip_n > 1 and hasattr(out, "hidden_states"):
                    hidden = out.hidden_states[-clip_skip_n]
                    hidden = text_encoder.text_model.final_layer_norm(hidden)
                else:
                    hidden = out.last_hidden_state
            embeddings.append(hidden)
        return torch.cat(embeddings, dim=1).to(dtype=dtype)

    def _eos_chunk(tokenizer, text_encoder, device, dtype) -> torch.Tensor:
        """Return a single EOS-padded 77-token chunk embedding for padding use."""
        bos = tokenizer.bos_token_id
        eos = tokenizer.eos_token_id
        input_ids = torch.tensor([[bos] + [eos] * 75 + [eos]], device=device)
        with torch.no_grad():
            hidden = text_encoder(input_ids).last_hidden_state
        return hidden.to(dtype=dtype)  # (1, 77, hidden)

    def _pad_chunks(a: torch.Tensor, b: torch.Tensor,
                    tokenizer, text_encoder, device, dtype) -> tuple:
        """Pad shorter tensor to same number of 77-token chunks as longer."""
        SZ = 77
        na, nb = a.shape[1] // SZ, b.shape[1] // SZ
        if na == nb:
            return a, b
        pad = _eos_chunk(tokenizer, text_encoder, device, dtype)
        if na < nb:
            a = torch.cat([a] + [pad] * (nb - na), dim=1)
        else:
            b = torch.cat([b] + [pad] * (na - nb), dim=1)
        return a, b

    def _encode_sdxl_branch(text: str, tokenizer, text_encoder, device, dtype,
                             clip_skip_n: int = 1) -> tuple:
        """
        Chunked encode for one SDXL text encoder branch.
        Returns (hidden_states (1,N*77,hidden), pooled (1,hidden)).
        Pooled is taken from the first chunk (ComfyUI convention).
        """
        ids = _tokenize_no_limit(tokenizer, text)
        CHUNK = 75
        bos = tokenizer.bos_token_id
        eos = tokenizer.eos_token_id
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos

        chunks = [ids[i:i + CHUNK] for i in range(0, max(len(ids), 1), CHUNK)] if ids else [[]]
        hidden_list, pooled_out = [], None

        for i, chunk in enumerate(chunks):
            chunk = (chunk + [pad] * CHUNK)[:CHUNK]
            input_ids = torch.tensor([[bos] + chunk + [eos]], device=device)
            with torch.no_grad():
                out = text_encoder(input_ids, output_hidden_states=True)
                if clip_skip_n > 1 and hasattr(out, "hidden_states"):
                    hidden = out.hidden_states[-clip_skip_n]
                    hidden = text_encoder.text_model.final_layer_norm(hidden)
                else:
                    # SDXL convention: use penultimate hidden state
                    hidden = out.hidden_states[-2]
            hidden_list.append(hidden)
            if i == 0:
                # Pooled output from text_embeds attribute (SDXL CLIPTextModelWithProjection)
                pooled_out = getattr(out, "text_embeds", None)

        hidden_cat = torch.cat(hidden_list, dim=1).to(dtype=dtype)
        return hidden_cat, pooled_out

    try:
        if is_sdxl:
            te1, te2   = pipe.text_encoder, pipe.text_encoder_2
            tok1, tok2 = pipe.tokenizer,    pipe.tokenizer_2
            dev = next(te1.parameters()).device
            dt  = next(te1.parameters()).dtype

            h1_pos, _        = _encode_sdxl_branch(full_prompt, tok1, te1, dev, dt, clip_skip)
            h1_neg, _        = _encode_sdxl_branch(full_neg,    tok1, te1, dev, dt, clip_skip)
            h2_pos, pool_pos = _encode_sdxl_branch(full_prompt, tok2, te2, dev, dt, clip_skip)
            h2_neg, pool_neg = _encode_sdxl_branch(full_neg,    tok2, te2, dev, dt, clip_skip)

            h1_pos, h1_neg = _pad_chunks(h1_pos, h1_neg, tok1, te1, dev, dt)
            h2_pos, h2_neg = _pad_chunks(h2_pos, h2_neg, tok2, te2, dev, dt)

            prompt_embeds = torch.cat([h1_pos, h2_pos], dim=-1)
            neg_embeds    = torch.cat([h1_neg, h2_neg], dim=-1)

            # Fallback pooled if text_embeds wasn't available
            if pool_pos is None:
                with torch.no_grad():
                    _t = te2(torch.tensor([[tok2.bos_token_id]], device=dev),
                             output_hidden_states=True)
                pool_pos = getattr(_t, "text_embeds",
                                   _t.last_hidden_state[:, 0, :])
            if pool_neg is None:
                pool_neg = torch.zeros_like(pool_pos)

            logger.info(
                f"SDXL chunked: pos={h2_pos.shape[1]} tokens "
                f"({h2_pos.shape[1]//77} chunk(s)) | "
                f"neg={h2_neg.shape[1]} tokens ({h2_neg.shape[1]//77} chunk(s))"
            )

            sdxl_kwargs = dict(
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=neg_embeds,
                pooled_prompt_embeds=pool_pos,
                negative_pooled_prompt_embeds=pool_neg,
                num_inference_steps=steps,
                guidance_scale=guidance,
                generator=generator,
            )

            if init_image is not None:
                init = init_image.resize((width, height))
                from diffusers import StableDiffusionXLImg2ImgPipeline
                img2img = StableDiffusionXLImg2ImgPipeline(
                    vae=pipe.vae,
                    text_encoder=pipe.text_encoder,
                    text_encoder_2=pipe.text_encoder_2,
                    tokenizer=pipe.tokenizer,
                    tokenizer_2=pipe.tokenizer_2,
                    unet=pipe.unet,
                    scheduler=pipe.scheduler,
                )
                result = img2img(image=init, strength=strength, **sdxl_kwargs).images[0]
            else:
                result = pipe(width=width, height=height, **sdxl_kwargs).images[0]

        else:
            # SD 1.x — chunk both prompts then pad to equal chunk count
            te  = pipe.text_encoder
            tok = pipe.tokenizer
            dev = next(te.parameters()).device
            dt  = next(te.parameters()).dtype

            pos_ids = _tokenize_no_limit(tok, full_prompt)
            neg_ids = _tokenize_no_limit(tok, full_neg)

            prompt_embeds = _encode_chunks(pos_ids, tok, te, dev, dt, clip_skip)
            neg_embeds    = _encode_chunks(neg_ids, tok, te, dev, dt, clip_skip)

            prompt_embeds, neg_embeds = _pad_chunks(
                prompt_embeds, neg_embeds, tok, te, dev, dt)

            logger.info(
                f"SD chunked: pos={prompt_embeds.shape[1]} tokens "
                f"({prompt_embeds.shape[1]//77} chunk(s)) | "
                f"neg={neg_embeds.shape[1]} tokens ({neg_embeds.shape[1]//77} chunk(s))"
            )

            sd_kwargs = dict(
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=neg_embeds,
                num_inference_steps=steps,
                guidance_scale=guidance,
                generator=generator,
            )

            if init_image is not None:
                init = init_image.resize((width, height))
                from diffusers import StableDiffusionImg2ImgPipeline
                img2img = StableDiffusionImg2ImgPipeline(
                    vae=pipe.vae,
                    text_encoder=pipe.text_encoder,
                    tokenizer=pipe.tokenizer,
                    unet=pipe.unet,
                    scheduler=pipe.scheduler,
                    safety_checker=None,
                    feature_extractor=None,
                    requires_safety_checker=False,
                )
                result = img2img(image=init, strength=strength, **sd_kwargs).images[0]
            else:
                result = pipe(width=width, height=height, **sd_kwargs).images[0]

        logger.info("Generation complete.")
        restore_clip(pipe)
        # Return raw image — post-processing is opt-in from the frontend
        return result

    except Exception as e:
        restore_clip(pipe)
        logger.exception("Generation failed inside pipe call")
        return generate_placeholder(f"Error: {e}", width, height)


def generate_placeholder(prompt: str, width: int = 512, height: int = 768) -> Image.Image:
    """Create a placeholder when SD is not available (demo mode)."""
    from PIL import ImageDraw, ImageFont

    # Create a stylized placeholder
    img = Image.new("RGB", (width, height), color=(245, 240, 255))
    draw = ImageDraw.Draw(img)

    # Comic panel border
    draw.rectangle([8, 8, width-8, height-8], outline=(20, 20, 30), width=4)
    draw.rectangle([14, 14, width-14, height-14], outline=(20, 20, 30), width=2)

    # Halftone pattern background
    for y in range(0, height, 16):
        for x in range(0, width, 16):
            r = 3 + int(2 * abs((x + y) % 20 - 10) / 10)
            draw.ellipse([x-r, y-r, x+r, y+r], fill=(220, 215, 240))

    # Notification text
    lines = [
        "⚡ WEBTOON STUDIO",
        "─" * 28,
        "DEMO MODE",
        "",
        "Install diffusers to",
        "enable AI generation:",
        "",
        "pip install torch",
        "pip install diffusers",
        "pip install transformers",
        "",
        "Prompt preview:",
        *[prompt[i:i+26] for i in range(0, min(len(prompt), 130), 26)]
    ]

    try:
        from PIL import ImageFont
        font_large = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
        font_med = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
        font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    except:
        font_large = font_med = font_small = ImageFont.load_default()

    y_cursor = height // 6
    for i, line in enumerate(lines):
        font = font_large if i == 0 else (font_med if i < 3 else font_small)
        color = (60, 40, 120) if i < 3 else (80, 80, 100)
        if line:
            bbox = draw.textbbox((0, 0), line, font=font)
            tw = bbox[2] - bbox[0]
            draw.text(((width - tw) // 2, y_cursor), line, fill=color, font=font)
        y_cursor += 22 if font == font_large else 18

    return img


# ─── API Routes ──────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_file("templates/index.html")

@app.route("/train")
def training_studio():
    return send_file("templates/training.html")

@app.route("/api/samplers")
def list_samplers():
    """Return available sampler names with display labels."""
    labels = {
        "default":           "Default (model's own)",
        "euler":             "Euler",
        "euler_a":           "Euler a  ⭐",
        "dpm++_2m":          "DPM++ 2M",
        "dpm++_2m_karras":   "DPM++ 2M Karras  ⭐",
        "dpm++_sde":         "DPM++ SDE",
        "dpm++_sde_karras":  "DPM++ SDE Karras",
        "dpm++_2s_a":        "DPM++ 2S a",
        "dpm++_2s_a_karras": "DPM++ 2S a Karras",
        "lms":               "LMS",
        "lms_karras":        "LMS Karras",
        "heun":              "Heun",
        "ddim":              "DDIM",
        "ddpm":              "DDPM",
        "pndm":              "PNDM",
        "unipc":             "UniPC",
        "deis":              "DEIS",
    }
    return jsonify([{"id": k, "label": v} for k, v in labels.items()])


@app.route("/favicon.ico")
def favicon():
    return send_from_directory("static", "favicon.ico", mimetype="image/vnd.microsoft.icon")


@app.route("/static/<path:path>")
def static_files(path):
    return send_from_directory("static", path)

@app.route("/api/status")
def status():
    try:
        import torch
        import diffusers
        gpu = torch.cuda.is_available()
        return jsonify({"sd_available": True, "gpu": gpu,
                        "diffusers_version": diffusers.__version__,
                        "mode": "full"})
    except ImportError:
        return jsonify({"sd_available": False, "gpu": False,
                        "mode": "demo",
                        "message": "Install torch + diffusers for AI generation"})


@app.route("/api/settings", methods=["GET", "POST"])
def settings():
    if request.method == "GET":
        s = get_settings()
        s["hf_token"] = "***" if s.get("hf_token") else ""
        return jsonify(s)
    data = request.json
    current = load_json(SETTINGS_FILE, {})
    if data.get("hf_token") == "***":
        data.pop("hf_token")
    current.update(data)
    save_json(SETTINGS_FILE, current)
    global _pipe, _pipe_model_id
    _pipe = None
    _pipe_model_id = None
    return jsonify({"ok": True})


# ── Characters ────────────────────────────────────────────────────────────
@app.route("/api/characters", methods=["GET"])
def list_characters():
    return jsonify(load_json(CHARACTERS_FILE, []))

@app.route("/api/characters", methods=["POST"])
def create_character():
    characters = load_json(CHARACTERS_FILE, [])
    data = request.json
    char = {
        "id": str(uuid.uuid4()),
        "name": data.get("name", "Character"),
        "trigger_word": data.get("trigger_word", ""),
        "description": data.get("description", ""),
        "training_status": "untrained",
        "lora_path": None,
        "training_images": [],
        "style_prompt": data.get("style_prompt", ""),
        "created_at": datetime.now().isoformat()
    }
    characters.append(char)
    save_json(CHARACTERS_FILE, characters)
    return jsonify(char)

@app.route("/api/characters/<char_id>", methods=["PUT"])
def update_character(char_id):
    characters = load_json(CHARACTERS_FILE, [])
    for i, c in enumerate(characters):
        if c["id"] == char_id:
            characters[i].update(request.json)
            characters[i]["id"] = char_id
            save_json(CHARACTERS_FILE, characters)
            return jsonify(characters[i])
    return jsonify({"error": "Not found"}), 404

@app.route("/api/characters/<char_id>", methods=["DELETE"])
def delete_character(char_id):
    characters = load_json(CHARACTERS_FILE, [])
    characters = [c for c in characters if c["id"] != char_id]
    save_json(CHARACTERS_FILE, characters)
    return jsonify({"ok": True})


@app.route("/api/characters/<char_id>/upload-training", methods=["POST"])
def upload_training_image(char_id):
    """Upload reference images for character training."""
    char_dir = UPLOAD_DIR / "characters" / char_id
    char_dir.mkdir(parents=True, exist_ok=True)

    if "image" not in request.files:
        return jsonify({"error": "No image"}), 400

    file = request.files["image"]
    img_id = str(uuid.uuid4())
    ext = Path(file.filename).suffix or ".png"
    save_path = char_dir / f"{img_id}{ext}"
    file.save(save_path)

    # Generate thumbnail
    img = Image.open(save_path)
    img.thumbnail((256, 256))
    thumb_path = char_dir / f"{img_id}_thumb.png"
    img.save(thumb_path)

    characters = load_json(CHARACTERS_FILE, [])
    for i, c in enumerate(characters):
        if c["id"] == char_id:
            if "training_images" not in characters[i]:
                characters[i]["training_images"] = []
            characters[i]["training_images"].append({
                "id": img_id,
                "path": str(save_path.relative_to(BASE_DIR)),
                "thumb": str(thumb_path.relative_to(BASE_DIR))
            })
            save_json(CHARACTERS_FILE, characters)
            return jsonify({"id": img_id, "thumb_url": f"/uploads/characters/{char_id}/{img_id}_thumb.png"})

    return jsonify({"error": "Character not found"}), 404


@app.route("/api/characters/<char_id>/train", methods=["POST"])
def train_character(char_id):
    """
    Launch character LoRA training via Hugging Face diffusers.
    This is async — returns job ID, poll /api/training/<job_id>/status.
    """
    import threading

    characters = load_json(CHARACTERS_FILE, [])
    char = next((c for c in characters if c["id"] == char_id), None)
    if not char:
        return jsonify({"error": "Character not found"}), 404

    training_images = char.get("training_images", [])
    if len(training_images) < 3:
        return jsonify({"error": "Need at least 3 training images"}), 400

    job_id = str(uuid.uuid4())
    jobs = load_json(DATA_DIR / "training_jobs.json", {})
    jobs[job_id] = {
        "char_id": char_id,
        "status": "queued",
        "progress": 0,
        "log": [],
        "created_at": datetime.now().isoformat()
    }
    save_json(DATA_DIR / "training_jobs.json", jobs)

    # Update character status
    for i, c in enumerate(characters):
        if c["id"] == char_id:
            characters[i]["training_status"] = "training"
            characters[i]["training_job"] = job_id
    save_json(CHARACTERS_FILE, characters)

    thread = threading.Thread(target=run_training, args=(job_id, char_id, char))
    thread.daemon = True
    thread.start()

    return jsonify({"job_id": job_id, "status": "queued"})


def run_training(job_id: str, char_id: str, char: dict):
    """Run LoRA training in background thread."""
    jobs_path = DATA_DIR / "training_jobs.json"

    def update_job(status, progress, log_msg):
        jobs = load_json(jobs_path, {})
        if job_id in jobs:
            jobs[job_id]["status"] = status
            jobs[job_id]["progress"] = progress
            jobs[job_id]["log"].append(f"[{datetime.now().strftime('%H:%M:%S')}] {log_msg}")
            save_json(jobs_path, jobs)

    try:
        update_job("running", 5, "Starting training setup...")

        try:
            from diffusers import StableDiffusionPipeline
            import torch
        except ImportError:
            update_job("demo", 100, "Training unavailable: install torch+diffusers. Character saved as reference-only.")
            chars = load_json(CHARACTERS_FILE, [])
            for i, c in enumerate(chars):
                if c["id"] == char_id:
                    chars[i]["training_status"] = "reference_only"
                    chars[i]["lora_path"] = None
            save_json(CHARACTERS_FILE, chars)
            return

        settings = get_settings()
        model_id = settings.get("model_id", "Linaqruf/anything-v3-1")

        update_job("running", 10, f"Loading base model: {model_id}")

        # Prepare training images
        char_dir = UPLOAD_DIR / "characters" / char_id
        training_dir = char_dir / "training_set"
        training_dir.mkdir(exist_ok=True)

        img_paths = []
        for img_data in char.get("training_images", []):
            src = BASE_DIR / img_data["path"]
            if src.exists():
                dst = training_dir / src.name
                shutil.copy2(src, dst)
                img_paths.append(dst)

        update_job("running", 20, f"Prepared {len(img_paths)} training images")

        # Try using diffusers train_dreambooth or textual_inversion
        # We'll use a simplified Textual Inversion approach
        try:
            from transformers import CLIPTokenizer, CLIPTextModel
            from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler
            import torch
            from torch.optim import AdamW
            from torch.utils.data import Dataset, DataLoader
            from torchvision import transforms

            update_job("running", 30, "Loading model components for Textual Inversion...")

            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if device == "cuda" else torch.float32

            tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
            text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder").to(device)
            vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=dtype).to(device)
            unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", torch_dtype=dtype).to(device)
            noise_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")

            update_job("running", 40, "Setting up textual inversion token...")

            trigger = char.get("trigger_word") or f"<{char['name'].lower().replace(' ', '_')}>"
            placeholder_token = trigger

            # Add placeholder token
            num_added = tokenizer.add_tokens(placeholder_token)
            text_encoder.resize_token_embeddings(len(tokenizer))

            token_id = tokenizer.convert_tokens_to_ids(placeholder_token)
            token_embeds = text_encoder.get_input_embeddings().weight.data
            init_text = char.get("description", "person")
            init_ids = tokenizer(init_text, return_tensors="pt", add_special_tokens=False).input_ids
            init_embed = token_embeds[init_ids[0]].mean(0)
            token_embeds[token_id] = init_embed

            # Freeze everything except the new embedding
            text_encoder.get_input_embeddings().requires_grad_(True)
            for param in text_encoder.parameters():
                param.requires_grad = False
            text_encoder.get_input_embeddings().weight.requires_grad_(True)

            vae.requires_grad_(False)
            unet.requires_grad_(False)

            # Dataset
            class CharDataset(Dataset):
                def __init__(self, image_paths, tokenizer, placeholder, size=512):
                    self.paths = image_paths
                    self.tokenizer = tokenizer
                    self.placeholder = placeholder
                    self.transform = transforms.Compose([
                        transforms.Resize((size, size)),
                        transforms.RandomHorizontalFlip(),
                        transforms.ToTensor(),
                        transforms.Normalize([0.5], [0.5])
                    ])
                def __len__(self): return len(self.paths)
                def __getitem__(self, i):
                    img = Image.open(self.paths[i]).convert("RGB")
                    pixel_values = self.transform(img)
                    prompt = f"a photo of {self.placeholder}"
                    ids = self.tokenizer(prompt, padding="max_length", truncation=True,
                                        max_length=77, return_tensors="pt").input_ids[0]
                    return {"pixel_values": pixel_values, "input_ids": ids}

            dataset = CharDataset([str(p) for p in img_paths], tokenizer, placeholder_token)
            loader = DataLoader(dataset, batch_size=1, shuffle=True)

            optimizer = AdamW([text_encoder.get_input_embeddings().weight], lr=5e-4)

            update_job("running", 50, "Training embeddings (500 steps)...")

            num_steps = 500
            step = 0
            text_encoder.train()
            vae.eval()
            unet.eval()

            for epoch in range(100):
                for batch in loader:
                    pixel_values = batch["pixel_values"].to(device, dtype=dtype)
                    input_ids = batch["input_ids"].to(device)

                    with torch.no_grad():
                        latents = vae.encode(pixel_values).latent_dist.sample() * vae.config.scaling_factor
                        noise = torch.randn_like(latents)
                        timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps,
                                                  (latents.shape[0],), device=device).long()
                        noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                    encoder_hidden_states = text_encoder(input_ids)[0]
                    noise_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample

                    loss = torch.nn.functional.mse_loss(noise_pred.float(), noise.float())
                    optimizer.zero_grad()
                    loss.backward()

                    # Only update the placeholder token
                    grads = text_encoder.get_input_embeddings().weight.grad
                    mask = torch.zeros_like(grads)
                    mask[token_id] = 1
                    grads *= mask
                    optimizer.step()

                    step += 1
                    if step % 50 == 0:
                        progress = 50 + int(50 * step / num_steps)
                        update_job("running", progress, f"Step {step}/{num_steps}, loss={loss.item():.4f}")
                    if step >= num_steps:
                        break
                if step >= num_steps:
                    break

            # Save learned embedding
            lora_dir = MODELS_DIR / char_id
            lora_dir.mkdir(exist_ok=True)
            embed_path = lora_dir / "learned_embeds.bin"
            learned_embed = text_encoder.get_input_embeddings().weight[token_id].detach().cpu()
            torch.save({placeholder_token: learned_embed}, embed_path)
            tokenizer.save_pretrained(str(lora_dir))

            update_job("completed", 100, f"Training complete! Embedding saved to {embed_path}")

            chars = load_json(CHARACTERS_FILE, [])
            for i, c in enumerate(chars):
                if c["id"] == char_id:
                    chars[i]["training_status"] = "trained"
                    chars[i]["lora_path"] = str(embed_path.relative_to(BASE_DIR))
                    chars[i]["trigger_word"] = placeholder_token
            save_json(CHARACTERS_FILE, chars)

        except Exception as e:
            update_job("failed", 0, f"Training error: {e}")
            chars = load_json(CHARACTERS_FILE, [])
            for i, c in enumerate(chars):
                if c["id"] == char_id:
                    chars[i]["training_status"] = "failed"
            save_json(CHARACTERS_FILE, chars)

    except Exception as e:
        update_job("failed", 0, f"Fatal error: {e}")


@app.route("/api/training/<job_id>/status")
def training_status(job_id):
    jobs = load_json(DATA_DIR / "training_jobs.json", {})
    if job_id not in jobs:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(jobs[job_id])


# ── Scene Generation ────────────────────────────────────────────────────────
@app.route("/api/generate", methods=["POST"])
def generate_scene():
    """
    Main generation endpoint.
    Accepts: prompt, negative_prompt, background_b64, character configs, item configs,
             generation settings, composition mode.
    """
    data = request.json

    prompt = data.get("prompt", "")
    negative_prompt = data.get("negative_prompt", "")
    # Append optional style suffix (user-controlled, not auto-injected)
    style_suffix = (data.get("style_suffix") or "").strip().strip(",").strip()
    if style_suffix:
        prompt = prompt.rstrip(", ") + ", " + style_suffix
    bg_b64 = data.get("background")
    character_configs = data.get("characters", [])
    item_configs = data.get("items", [])
    settings_override = data.get("settings", {})
    generation_mode = data.get("mode", "compose")
    # Allow caller to specify a model; falls back to the active model in settings
    req_model_id = data.get("model_id") or None

    settings = get_settings()
    width    = int(settings_override.get("width")    or settings.get("width", 512))
    height   = int(settings_override.get("height")   or settings.get("height", 768))
    steps    = int(settings_override.get("steps")    or settings.get("default_steps", 25))
    guidance = float(settings_override.get("guidance") if settings_override.get("guidance") is not None
                     else settings.get("default_guidance", 7.5))
    strength = float(settings_override.get("strength") if settings_override.get("strength") is not None
                     else 0.75)
    # composition_strength: how strongly the layout guides generation (separate from img2img strength).
    # Lower = layout preserved more. Default 0.55 balances composition fidelity with style freedom.
    composition_strength = float(settings_override.get("composition_strength")
                                  if settings_override.get("composition_strength") is not None
                                  else 0.55)
    sampler   = settings_override.get("sampler", "euler_a") or "euler_a"
    clip_skip = int(settings_override.get("clip_skip") or 1)
    post_process = bool(settings_override.get("post_process", False))

    raw_seed = settings_override.get("seed")
    try:
        seed = int(raw_seed)
    except (TypeError, ValueError):
        seed = -1

    if seed < 0:
        import random
        seed = random.randint(0, 2**32 - 1)

    # Resolve which model to use and log everything
    effective_model = req_model_id or settings.get("model_id", "")
    logger.info(
        f"=== Generate request ===\n"
        f"  mode={generation_mode} | model={effective_model} | size={width}x{height}\n"
        f"  steps={steps} | cfg={guidance} | strength={strength} | "
        f"comp_strength={composition_strength} | seed={seed}\n"
        f"  sampler={sampler} | clip_skip={clip_skip}\n"
        f"  prompt: {prompt[:200]}\n"
        f"  negative: {negative_prompt[:200]}"
    )

    try:
        if generation_mode == "compose":
            # Pure composition mode: composite uploaded images without AI generation
            # Load background
            if bg_b64:
                bg = b64_to_img(bg_b64).convert("RGB")
            else:
                bg = Image.new("RGB", (width, height), (240, 235, 255))

            # Load characters
            chars = []
            for cc in character_configs:
                if cc.get("image"):
                    img = b64_to_img(cc["image"])
                    chars.append((img, cc))

            # Load items
            items_list = []
            for ic in item_configs:
                if ic.get("image"):
                    img = b64_to_img(ic["image"])
                    items_list.append((img, ic))

            result = composite_scene(bg, chars, items_list)
            if post_process:
                result = apply_webtoon_style(result)

        elif generation_mode in ("generate", "hybrid"):
            # Both modes use the same pipeline:
            #   1. Build full prompt (base + character trigger words)
            #   2. Composite reference images (bg + characters + items) into init_image
            #   3. Run img2img with composition_strength if reference images exist,
            #      otherwise run pure txt2img
            #
            # generate = AI drives content, layout is a soft guide
            # hybrid   = layout is primary, AI refines style/quality on top

            chars_data = load_json(CHARACTERS_FILE, [])

            # Build enriched prompt with character trigger words
            char_prompts = []
            for cc in character_configs:
                char_id = cc.get("char_id")
                if char_id:
                    char_info = next((c for c in chars_data if c["id"] == char_id), None)
                    if char_info:
                        tw   = char_info.get("trigger_word", "")
                        desc = char_info.get("style_prompt", char_info.get("description", ""))
                        if tw:
                            char_prompts.append(f"{tw}, {desc}")
                        elif desc:
                            char_prompts.append(desc)

            full_prompt = prompt
            if char_prompts:
                full_prompt = prompt + ", " + ", ".join(char_prompts)

            # Resolve LoRA path from first trained character
            lora_path = None
            for cc in character_configs:
                char_id = cc.get("char_id")
                if char_id:
                    char_info = next((c for c in chars_data if c["id"] == char_id), None)
                    if char_info and char_info.get("lora_path"):
                        lora_path = char_info["lora_path"]
                        break

            # ── Composite reference images into a layout guide ─────────────
            has_bg   = bool(bg_b64)
            has_char = any(cc.get("image") for cc in character_configs)
            has_item = any(ic.get("image") for ic in item_configs)
            has_any_ref = has_bg or has_char or has_item

            init_img = None
            if has_any_ref:
                # Background: use uploaded or neutral grey canvas
                if has_bg:
                    bg_ref = b64_to_img(bg_b64).convert("RGB")
                else:
                    bg_ref = Image.new("RGB", (width, height), (180, 180, 190))

                chars_ref = [(b64_to_img(cc["image"]), cc)
                             for cc in character_configs if cc.get("image")]
                items_ref = [(b64_to_img(ic["image"]), ic)
                             for ic in item_configs      if ic.get("image")]

                if chars_ref or items_ref:
                    # composite_scene works at 800×1100 then we resize to target
                    composed_ref = composite_scene(
                        bg_ref.resize((800, 1100), Image.LANCZOS),
                        chars_ref, items_ref
                    ).convert("RGB").resize((width, height), Image.LANCZOS)
                else:
                    composed_ref = bg_ref.resize((width, height), Image.LANCZOS)

                init_img = composed_ref
                eff_strength = composition_strength if generation_mode == "generate" else strength
                logger.info(
                    f"{generation_mode} mode: init_image composed "
                    f"(bg={has_bg}, chars={len(chars_ref)}, items={len(items_ref)}) | "
                    f"effective_strength={eff_strength:.2f}"
                )
            else:
                eff_strength = strength
                logger.info(f"{generation_mode} mode: no reference images — pure txt2img")

            result = generate_with_sd(
                full_prompt, negative_prompt, width, height,
                steps, guidance, seed,
                init_img,
                eff_strength,
                lora_path,
                model_id=effective_model,
                sampler=sampler,
                clip_skip=clip_skip,
            )
        else:
            return jsonify({"error": f"Unknown mode: {generation_mode}"}), 400

        # Save output
        out_id = str(uuid.uuid4())
        out_path = OUTPUT_DIR / f"{out_id}.png"
        result.save(out_path)

        # Save metadata
        meta = {
            "id": out_id,
            "prompt": prompt,
            "mode": generation_mode,
            "model": effective_model,
            "seed": seed,
            "steps": steps,
            "guidance": guidance,
            "sampler": sampler,
            "clip_skip": clip_skip,
            "width": width,
            "height": height,
            "settings": settings_override,
            "created_at": datetime.now().isoformat()
        }
        save_json(OUTPUT_DIR / f"{out_id}.json", meta)

        return jsonify({
            "id": out_id,
            "image": img_to_b64(result),
            "seed": seed,
            "model": effective_model,
            "prompt": prompt
        })

    except Exception as e:
        logger.exception("Generation error")
        return jsonify({"error": str(e)}), 500


@app.route("/api/outputs")
def list_outputs():
    outputs = []
    for p in sorted(OUTPUT_DIR.glob("*.json"), reverse=True)[:50]:
        try:
            meta = load_json(p)
            img_path = OUTPUT_DIR / f"{meta['id']}.png"
            if img_path.exists():
                meta["url"] = f"/api/outputs/{meta['id']}/image"
                outputs.append(meta)
        except:
            pass
    return jsonify(outputs)


@app.route("/api/outputs/<out_id>/image")
def get_output_image(out_id):
    path = OUTPUT_DIR / f"{out_id}.png"
    if path.exists():
        return send_file(path, mimetype="image/png")
    return jsonify({"error": "Not found"}), 404


@app.route("/api/outputs/<out_id>", methods=["DELETE"])
def delete_output(out_id):
    for ext in [".png", ".json"]:
        p = OUTPUT_DIR / f"{out_id}{ext}"
        if p.exists():
            p.unlink()
    return jsonify({"ok": True})


@app.route("/uploads/<path:path>")
def serve_upload(path):
    return send_from_directory(str(UPLOAD_DIR), path)


# ── Model Manager API ─────────────────────────────────────────────────────────

def _mgr():
    if model_mgr is None:
        from flask import abort
        abort(503, "model_manager.py not found")
    return model_mgr


@app.route("/api/models/catalogue")
def models_catalogue():
    """Full catalogue: curated models with local download status."""
    return jsonify(_mgr().get_catalogue_with_status())


@app.route("/api/models/local")
def models_local():
    """Only locally registered models."""
    return jsonify(_mgr().load_registry())


@app.route("/api/models/disk")
def models_disk():
    """Disk usage statistics."""
    return jsonify(_mgr().disk_usage())


@app.route("/api/models/<model_id>/verify")
def model_verify(model_id):
    return jsonify(_mgr().verify_model(model_id))


@app.route("/api/models/<model_id>", methods=["DELETE"])
def model_delete(model_id):
    # Unload from memory if active
    global _pipe, _pipe_model_id
    if _pipe_model_id == model_id:
        _pipe = None
        _pipe_model_id = None
    ok = _mgr().delete_model(model_id)
    return jsonify({"ok": ok})


@app.route("/api/models/<model_id>/activate", methods=["POST"])
def model_activate(model_id):
    """Set a local model as the active generation model."""
    global _pipe, _pipe_model_id
    mgr = _mgr()
    entry = mgr.get_model_entry(model_id)
    if not entry:
        return jsonify({"error": "Model not in registry"}), 404
    if entry.get("status") != "ready":
        return jsonify({"error": "Model is not ready"}), 400

    # Update settings
    current = load_json(SETTINGS_FILE, {})
    current["model_id"] = model_id
    save_json(SETTINGS_FILE, current)

    # Clear cached pipeline so it reloads
    _pipe = None
    _pipe_model_id = None

    return jsonify({"ok": True, "active_model": model_id})


@app.route("/api/models/download/hf", methods=["POST"])
def download_hf():
    """
    Start an async download of a Hugging Face diffusers repo.
    Body: { model_id, hf_repo, display_name }
    """
    import threading
    data = request.json
    model_id = data.get("model_id") or data.get("hf_repo", "").replace("/", "-")
    hf_repo = data.get("hf_repo", "").strip()
    if not hf_repo:
        return jsonify({"error": "hf_repo is required"}), 400

    job_id = str(uuid.uuid4())
    mgr = _mgr()
    mgr.start_download_job(job_id, model_id, f"Downloading {hf_repo}")

    settings = get_settings()
    hf_token = settings.get("hf_token") or None

    def run():
        try:
            mgr.download_hf_model(model_id, hf_repo, hf_token, job_id)
            # Patch in display name if provided
            if data.get("display_name"):
                entry = mgr.get_model_entry(model_id)
                if entry:
                    entry["name"] = data["display_name"]
                    mgr.upsert_model(entry)
        except Exception as e:
            logger.error(f"HF download failed: {e}")

    threading.Thread(target=run, daemon=True).start()
    return jsonify({"job_id": job_id, "model_id": model_id})


@app.route("/api/models/download/url", methods=["POST"])
def download_url():
    """
    Download a single .safetensors / .ckpt from a direct URL (CivitAI, etc).
    Body: { model_id, url, filename, display_name }
    """
    import threading
    data = request.json
    url = data.get("url", "").strip()
    if not url:
        return jsonify({"error": "url is required"}), 400

    filename = data.get("filename") or url.split("?")[0].split("/")[-1]
    model_id = data.get("model_id") or filename.replace(".safetensors", "").replace(".ckpt", "")
    job_id = str(uuid.uuid4())
    mgr = _mgr()
    mgr.start_download_job(job_id, model_id, f"Downloading {filename}")

    settings = get_settings()
    hf_token = settings.get("hf_token") or None

    def run():
        try:
            mgr.download_single_file(model_id, url, filename, hf_token, job_id)
            if data.get("display_name"):
                entry = mgr.get_model_entry(model_id)
                if entry:
                    entry["name"] = data["display_name"]
                    mgr.upsert_model(entry)
        except Exception as e:
            logger.error(f"URL download failed: {e}")

    threading.Thread(target=run, daemon=True).start()
    return jsonify({"job_id": job_id, "model_id": model_id})


@app.route("/api/models/import/local", methods=["POST"])
def import_local():
    """
    Register or copy a local .safetensors/.ckpt/diffusers folder.
    Body: { path, model_name, copy }  — path is absolute path on the server machine.
    """
    data = request.json
    path = data.get("path", "").strip()
    if not path:
        return jsonify({"error": "path is required"}), 400
    if not os.path.exists(path):
        return jsonify({"error": f"Path does not exist: {path}"}), 400

    try:
        entry = _mgr().import_local_file(
            path,
            model_name=data.get("model_name"),
            copy=data.get("copy", False)
        )
        return jsonify({"ok": True, "model": entry})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/models/import/upload", methods=["POST"])
def import_upload():
    """
    Upload a .safetensors or .ckpt file directly via multipart form.
    For smaller models or LoRAs (up to 200MB enforced by MAX_CONTENT_LENGTH).
    """
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    model_name = request.form.get("model_name") or file.filename.replace(".safetensors", "").replace(".ckpt", "")

    allowed_ext = {".safetensors", ".ckpt", ".bin", ".pt"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed_ext:
        return jsonify({"error": f"Unsupported file type: {ext}"}), 400

    dest_dir = MODELS_DIR / "ckpt"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_file = dest_dir / file.filename
    file.save(str(dest_file))

    try:
        entry = _mgr().import_local_file(str(dest_file), model_name=model_name, copy=False)
        return jsonify({"ok": True, "model": entry})
    except Exception as e:
        dest_file.unlink(missing_ok=True)
        return jsonify({"error": str(e)}), 500


@app.route("/api/models/jobs")
def list_download_jobs():
    return jsonify(_mgr().list_jobs())


@app.route("/api/models/jobs/<job_id>")
def get_download_job(job_id):
    job = _mgr().get_job(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(job)


@app.route("/api/projects", methods=["GET"])
def list_projects():
    return jsonify(load_json(PROJECTS_FILE, []))


# ── Training Engine API ───────────────────────────────────────────────────────

def _te():
    if training_engine is None:
        from flask import abort
        abort(503, "training_engine.py not found")
    return training_engine


@app.route("/api/training/local-models")
def training_local_models():
    """Return only fully-downloaded local models suitable for training."""
    if model_mgr is None:
        return jsonify([])
    registry = model_mgr.load_registry()
    result = []
    for m in registry:
        if m.get("status") != "ready":
            continue
        lp = m.get("local_path", "")
        if not lp or not Path(lp).exists():
            continue
        result.append({
            "id":         m["id"],
            "name":       m.get("name", m["id"]),
            "local_path": lp,
            "format":     m.get("model_format", "diffusers"),
            "size_mb":    m.get("disk_size_mb", 0),
        })
    return jsonify(result)


@app.route("/api/training/concept-types")
def get_concept_types():
    """Return all supported concept types with their configs."""
    return jsonify(CONCEPT_CONFIGS)


@app.route("/api/training/concepts", methods=["GET"])
def list_concepts():
    """List all trained concepts (LoRAs + embeddings)."""
    if training_engine is None:
        return jsonify([])
    concepts = _te().list_loras()
    return jsonify(concepts)


@app.route("/api/training/concepts/<concept_id>", methods=["DELETE"])
def delete_concept(concept_id):
    loras_dir = BASE_DIR / "loras"
    concept_dir = loras_dir / concept_id
    if concept_dir.exists():
        shutil.rmtree(concept_dir)
    return jsonify({"ok": True})


@app.route("/api/training/jobs", methods=["GET"])
def list_training_jobs_v2():
    if training_engine is None:
        return jsonify([])
    return jsonify(_te().list_jobs())


@app.route("/api/training/jobs/<job_id>", methods=["GET"])
def get_training_job_v2(job_id):
    job = _te().get_job(job_id)
    if not job:
        return jsonify({"error": "Not found"}), 404
    return jsonify(job)


@app.route("/api/training/jobs/<job_id>/cancel", methods=["POST"])
def cancel_training_job(job_id):
    _te().cancel_job(job_id)
    return jsonify({"ok": True})


@app.route("/api/training/jobs/<job_id>", methods=["DELETE"])
def delete_training_job(job_id):
    _te().delete_job(job_id)
    return jsonify({"ok": True})


@app.route("/api/training/concepts/<concept_id>/previews/<int:idx>")
def get_preview_image(concept_id, idx):
    """Serve a preview image for a trained concept."""
    preview_dir = BASE_DIR / "loras" / concept_id / "previews"
    previews = sorted(preview_dir.glob("preview_*.png")) if preview_dir.exists() else []
    if idx < len(previews):
        return send_file(str(previews[idx]), mimetype="image/png")
    return jsonify({"error": "Not found"}), 404


@app.route("/api/training/upload-images", methods=["POST"])
def upload_training_images():
    """
    Upload reference images for any concept type.
    Returns list of saved file paths.
    """
    concept_id = request.form.get("concept_id") or str(uuid.uuid4())
    concept_type = request.form.get("concept_type", "character")

    upload_dir = UPLOAD_DIR / "training" / concept_id
    upload_dir.mkdir(parents=True, exist_ok=True)

    saved = []
    for f in request.files.getlist("images"):
        img_id = str(uuid.uuid4())[:8]
        ext = Path(f.filename).suffix or ".png"
        dest = upload_dir / f"{img_id}{ext}"
        f.save(str(dest))

        # Generate thumbnail
        try:
            img = Image.open(dest).convert("RGB")
            img.thumbnail((200, 200))
            thumb = upload_dir / f"{img_id}_thumb.png"
            img.save(str(thumb))
            thumb_url = f"/api/training/images/{concept_id}/{img_id}_thumb.png"
        except Exception:
            thumb_url = None

        saved.append({
            "id": img_id,
            "path": str(dest),
            "thumb_url": thumb_url,
            "filename": f.filename,
        })

    return jsonify({"concept_id": concept_id, "images": saved})


@app.route("/api/training/images/<concept_id>/<filename>")
def serve_training_image(concept_id, filename):
    d = UPLOAD_DIR / "training" / concept_id
    return send_from_directory(str(d), filename)


@app.route("/api/training/resize-preview", methods=["POST"])
def resize_preview():
    """
    Given an uploaded image path and a target resolution, return:
      - original dimensions
      - what action will be taken (ok / resized / padded / upscaled)
      - a base64 preview of the processed image
    Body: { path: str, resolution: int }
    """
    data = request.json
    path = data.get("path", "")
    resolution = int(data.get("resolution", 512))

    if not path or not Path(path).exists():
        return jsonify({"error": "File not found"}), 404

    try:
        from PIL import Image as _Image
        orig = _Image.open(path)
        orig_w, orig_h = orig.size

        te = _te()
        processed, action = te._load_and_resize(Path(path), resolution)

        buf = BytesIO()
        processed.save(buf, format="JPEG", quality=80)
        buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode("ascii")

        return jsonify({
            "original_size": [orig_w, orig_h],
            "output_size": [resolution, resolution],
            "action": action,
            "action_label": {
                "ok": "✓ Already correct size",
                "resized": "↔ Cropped & resized",
                "padded": "☐ Letterboxed with padding",
                "upscaled": "⬆ Upscaled (small source)",
            }.get(action, action),
            "preview_b64": f"data:image/jpeg;base64,{b64}",
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/training/start", methods=["POST"])
def start_training_v2():
    """
    Start a training job for any concept type.

    Body:
    {
      concept_id: str,
      concept_name: str,
      concept_type: "character" | "action" | "item" | "background" | "style",
      trigger_word: str,
      method: "lora" | "ti" | "dreambooth",
      image_paths: [str],           # absolute paths returned by upload endpoint
      steps: int,
      lora_rank: int,
      learning_rate: float,
      resolution: int,
      prior_preservation: bool,
      augment_flip: bool,
      augment_crop: bool,
      augment_color: bool,
      description: str,
    }
    """
    data = request.json
    te = _te()

    concept_type = data.get("concept_type", "character")
    type_cfg = CONCEPT_CONFIGS.get(concept_type, {})
    method = data.get("method") or type_cfg.get("default_method", "lora")

    concept_id = data.get("concept_id") or str(uuid.uuid4())[:12]
    trigger = data.get("trigger_word", "").strip()
    if not trigger:
        name = data.get("concept_name", "concept").lower().replace(" ", "_")
        template = type_cfg.get("default_trigger_template", "{name}")
        trigger = template.replace("{name}", name)

    image_paths = data.get("image_paths", [])

    # Filter out blanks and blob: URLs (client-side only refs that have no server path)
    valid_paths = [p for p in image_paths if p and not str(p).startswith("blob:")]

    min_required = type_cfg.get("min_images", 3)
    if len(valid_paths) < min_required:
        return jsonify({
            "error": (
                f"Not enough training images. "
                f"Need at least {min_required} for '{concept_type}' training, "
                f"but only {len(valid_paths)} valid server-side paths were received. "
                f"Make sure images have fully uploaded before starting training."
            )
        }), 400

    settings = get_settings()
    active_model_id = settings.get("model_id", "")

    # Resolve to a local path — training requires a fully downloaded local model
    base_model = None
    if model_mgr:
        entry = model_mgr.get_model_entry(active_model_id)
        if entry and entry.get("status") == "ready" and entry.get("local_path"):
            local = Path(entry["local_path"])
            if local.exists():
                base_model = str(local)

    # Also accept if active_model_id itself is already an absolute local path
    if not base_model and active_model_id:
        p = Path(active_model_id)
        if p.exists():
            base_model = str(p)

    if not base_model:
        return jsonify({
            "error": (
                "No local model available for training. "
                f"The active model '{active_model_id}' has not been downloaded locally. "
                "Go to Models → download a model first, then activate it."
            )
        }), 400

    config = TrainingConfig(
        concept_id=concept_id,
        concept_name=data.get("concept_name", concept_id),
        concept_type=concept_type,
        trigger_word=trigger,
        method=method,
        base_model_id=base_model,
        image_paths=valid_paths,
        output_dir=str(BASE_DIR / "loras" / concept_id),
        steps=int(data.get("steps") or type_cfg.get(f"{method}_steps", 1000)),
        lora_rank=int(data.get("lora_rank") or type_cfg.get("lora_rank", 16)),
        lora_alpha=int(data.get("lora_alpha", 16)),
        learning_rate=float(data.get("learning_rate", 1e-4)),
        ti_learning_rate=float(data.get("ti_learning_rate", 5e-4)),
        batch_size=int(data.get("batch_size", 1)),
        resolution=int(data.get("resolution", 512)),
        gradient_accumulation=int(data.get("gradient_accumulation", 4)),
        class_prompt=data.get("class_prompt") or type_cfg.get("class_prompt", ""),
        prior_preservation=bool(data.get("prior_preservation", False)),
        prior_loss_weight=float(data.get("prior_loss_weight", 1.0)),
        num_class_images=int(data.get("num_class_images", 50)),
        augment_flip=bool(data.get("augment_flip", True)),
        augment_crop=bool(data.get("augment_crop", True)),
        augment_color=bool(data.get("augment_color", False)),
        save_every_n_steps=int(data.get("save_every_n_steps", 250)),
        seed=int(data.get("seed", 42)),
        description=data.get("description", ""),
    )

    job_id = te.start_training(config)
    return jsonify({"job_id": job_id, "concept_id": concept_id, "trigger_word": trigger})


@app.route("/api/training/apply-to-prompt", methods=["POST"])
def apply_concepts_to_prompt():
    """
    Given a list of concept_ids, return an enriched prompt with trigger words.
    """
    data = request.json
    prompt = data.get("prompt", "")
    concept_ids = data.get("concept_ids", [])

    if training_engine is None:
        return jsonify({"prompt": prompt, "additions": []})

    loras = {l["concept_id"]: l for l in training_engine.list_loras() if "concept_id" in l}
    additions = []
    enriched = prompt

    for cid in concept_ids:
        if cid in loras:
            tw = loras[cid].get("trigger_word", "")
            if tw and tw not in enriched:
                enriched = (enriched + ", " + tw).strip(", ")
                additions.append({"concept_id": cid, "trigger_word": tw})

    return jsonify({"prompt": enriched, "additions": additions})



@app.route("/api/projects", methods=["POST"])
def save_project():
    projects = load_json(PROJECTS_FILE, [])
    data = request.json
    pid = data.get("id") or str(uuid.uuid4())
    project = {
        "id": pid,
        "name": data.get("name", "Untitled Scene"),
        "data": data.get("data", {}),
        "updated_at": datetime.now().isoformat()
    }
    existing = next((i for i, p in enumerate(projects) if p["id"] == pid), None)
    if existing is not None:
        projects[existing] = project
    else:
        projects.insert(0, project)
    save_json(PROJECTS_FILE, projects[:50])
    return jsonify(project)

@app.route("/api/projects/<pid>", methods=["DELETE"])
def delete_project(pid):
    projects = load_json(PROJECTS_FILE, [])
    save_json(PROJECTS_FILE, [p for p in projects if p["id"] != pid])
    return jsonify({"ok": True})


if __name__ == "__main__":
    import sys

    print("\n" + "="*60)
    print("  🎨 WEBTOON STUDIO - AI Scene Generator")
    print("="*60)
    print(f"  Studio:   http://localhost:5000")
    print(f"  Training: http://localhost:5000/train")
    print(f"  Outputs:  {OUTPUT_DIR}")
    print("="*60 + "\n")

    # On Windows the Werkzeug debug reloader uses spawn-based multiprocessing
    # which re-imports app.py in a child process and can cause connection resets.
    # Use_reloader=False avoids this; debug logging still works via Flask logger.
    is_windows = sys.platform.startswith("win")
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True,
        threaded=True,
        use_reloader=not is_windows,   # reloader off on Windows
    )
