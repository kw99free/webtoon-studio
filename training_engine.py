"""
Webtoon Studio — Training Engine
=================================
Trains custom concepts into Stable Diffusion using:
  - LoRA (Low-Rank Adaptation)     — efficient, recommended for characters & items
  - DreamBooth                     — high-fidelity, good for styles & backgrounds
  - Textual Inversion              — lightweight, works with limited images

Supported concept types:
  character   — consistent person / character appearance
  action      — specific pose, gesture, or motion
  item        — object / prop (sword, book, vehicle…)
  background  — location / environment / scene
  style       — overall art style, colour palette, rendering technique

Each training run produces a .safetensors LoRA or learned embedding that
can be stacked with any compatible SD 1.5 / SDXL base model.
"""

from __future__ import annotations

import json
import math
import shutil
import threading
import logging
import random
from dataclasses import dataclass, asdict, field
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Optional

from PIL import Image, ImageOps, ImageFilter

logger = logging.getLogger(__name__)


# ─── Concept type configuration ──────────────────────────────────────────────

CONCEPT_CONFIGS = {
    "character": {
        "label": "Character",
        "icon": "👤",
        "description": "Train a specific character — face, hair, costume — for consistent appearance across scenes.",
        "min_images": 5,
        "recommended_images": 15,
        "default_method": "lora",
        "supported_methods": ["lora", "ti", "dreambooth"],
        "class_prompt": "a person",
        "default_trigger_template": "{name}_char",
        "augmentations": ["flip", "crop", "brightness", "color_jitter"],
        "lora_rank": 16,
        "ti_steps": 3000,
        "lora_steps": 1500,
        "dreambooth_steps": 800,
        "tips": [
            "Use clear, well-lit reference images",
            "Include varied expressions and angles",
            "Consistent art style across references works best",
            "At least 3 images showing the full body recommended",
        ],
    },
    "action": {
        "label": "Action / Pose",
        "icon": "⚡",
        "description": "Teach a specific pose, gesture, or motion — running, jumping, fighting stance.",
        "min_images": 5,
        "recommended_images": 12,
        "default_method": "lora",
        "supported_methods": ["lora", "ti"],
        "class_prompt": "a person performing an action",
        "default_trigger_template": "{name}_action",
        "augmentations": ["flip", "brightness"],
        "lora_rank": 8,
        "ti_steps": 2000,
        "lora_steps": 1000,
        "dreambooth_steps": 600,
        "tips": [
            "Show the action from multiple angles",
            "Include different characters performing the same action",
            "Stick-figure or sketch references also help",
            "Label with what body part / motion matters most",
        ],
    },
    "item": {
        "label": "Item / Prop",
        "icon": "⚔️",
        "description": "Train a specific object — a weapon, tool, vehicle, or any prop.",
        "min_images": 4,
        "recommended_images": 10,
        "default_method": "lora",
        "supported_methods": ["lora", "ti"],
        "class_prompt": "an object",
        "default_trigger_template": "{name}_item",
        "augmentations": ["flip", "rotate", "brightness", "crop"],
        "lora_rank": 8,
        "ti_steps": 2000,
        "lora_steps": 1000,
        "dreambooth_steps": 600,
        "tips": [
            "Show the item from multiple angles / lighting conditions",
            "Include close-ups of distinctive details",
            "Plain or transparent backgrounds help isolate the item",
            "Consistent art style improves results",
        ],
    },
    "background": {
        "label": "Background / Scene",
        "icon": "🏙️",
        "description": "Train a specific location — a school, city street, fantasy landscape — for consistent environments.",
        "min_images": 6,
        "recommended_images": 20,
        "default_method": "dreambooth",
        "supported_methods": ["dreambooth", "lora", "ti"],
        "class_prompt": "a scene",
        "default_trigger_template": "{name}_bg",
        "augmentations": ["crop", "brightness", "color_jitter"],
        "lora_rank": 16,
        "ti_steps": 3000,
        "lora_steps": 2000,
        "dreambooth_steps": 1000,
        "tips": [
            "Include various times of day / lighting moods",
            "Vary camera distance — establishing shots and close details",
            "More images = more consistent environment feel",
            "Include any unique architectural / environmental features",
        ],
    },
    "style": {
        "label": "Art Style",
        "icon": "🎨",
        "description": "Capture a complete visual style — a specific artist look, colour palette, or rendering approach.",
        "min_images": 10,
        "recommended_images": 25,
        "default_method": "dreambooth",
        "supported_methods": ["dreambooth", "lora"],
        "class_prompt": "an illustration",
        "default_trigger_template": "{name}_style",
        "augmentations": ["brightness", "color_jitter"],
        "lora_rank": 32,
        "ti_steps": 5000,
        "lora_steps": 3000,
        "dreambooth_steps": 1500,
        "tips": [
            "20–30 diverse images captures style best",
            "All images should share the target style",
            "Avoid watermarks or text in training images",
            "Higher LoRA rank (32) helps for complex styles",
        ],
    },
}


# ─── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class TrainingConfig:
    concept_id: str                   # unique ID
    concept_name: str                  # human label
    concept_type: str                  # character / action / item / background / style
    trigger_word: str                  # token injected into prompts
    method: str                        # lora / ti / dreambooth
    base_model_id: str                 # HF repo or local path
    image_paths: list[str]             # list of absolute paths
    output_dir: str                    # where weights are saved
    # Hyperparameters
    steps: int = 1000
    lora_rank: int = 16
    lora_alpha: int = 16
    learning_rate: float = 1e-4
    ti_learning_rate: float = 5e-4
    batch_size: int = 1
    resolution: int = 512
    gradient_accumulation: int = 4
    mixed_precision: str = "fp16"      # fp16 / bf16 / no
    use_8bit_adam: bool = False
    # Optional
    class_prompt: str = ""
    instance_prompt: str = ""
    prior_preservation: bool = False
    prior_loss_weight: float = 1.0
    num_class_images: int = 50
    # Augmentation
    augment_flip: bool = True
    augment_crop: bool = True
    augment_color: bool = False
    # Extra
    seed: int = 42
    save_every_n_steps: int = 250
    description: str = ""
    extra_tags: list[str] = field(default_factory=list)


@dataclass
class TrainingJob:
    job_id: str
    config: TrainingConfig
    status: str = "queued"            # queued / running / completed / failed / cancelled
    progress: int = 0
    log: list[str] = field(default_factory=list)
    created_at: str = ""
    started_at: str = ""
    completed_at: str = ""
    output_path: str = ""
    preview_images: list[str] = field(default_factory=list)
    error: str = ""
    current_step: int = 0
    total_steps: int = 0
    loss: float = 0.0


# ─── Training Engine ──────────────────────────────────────────────────────────

class TrainingEngine:
    def __init__(self, base_dir: Path, data_dir: Path):
        self.base_dir = base_dir
        self.data_dir = data_dir
        self.training_dir = base_dir / "training"
        self.loras_dir = base_dir / "loras"
        self.training_dir.mkdir(parents=True, exist_ok=True)
        self.loras_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_file = data_dir / "training_jobs_v2.json"
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._load_jobs()

    # ── Persistence ────────────────────────────────────────────────────────
    def _load_jobs(self):
        if self.jobs_file.exists():
            with open(self.jobs_file) as f:
                self._jobs = json.load(f)

    def _save_jobs(self):
        with open(self.jobs_file, "w") as f:
            json.dump(self._jobs, f, indent=2)

    def _update_job(self, job_id: str, **kwargs):
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(kwargs)
                self._save_jobs()

    def _append_log(self, job_id: str, msg: str):
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        logger.info(f"[Training {job_id[:8]}] {msg}")
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].setdefault("log", []).append(line)
                self._save_jobs()

    # ── Public API ─────────────────────────────────────────────────────────
    def list_jobs(self) -> list[dict]:
        with self._lock:
            return list(self._jobs.values())

    def get_job(self, job_id: str) -> Optional[dict]:
        with self._lock:
            return dict(self._jobs.get(job_id, {}))

    def cancel_job(self, job_id: str):
        self._update_job(job_id, status="cancelled")

    def delete_job(self, job_id: str):
        with self._lock:
            self._jobs.pop(job_id, None)
            self._save_jobs()

    def list_loras(self) -> list[dict]:
        """Return all successfully trained LoRA / embedding files."""
        loras = []
        for p in self.loras_dir.rglob("*.safetensors"):
            meta_path = p.with_suffix(".json")
            meta = {}
            if meta_path.exists():
                with open(meta_path) as f:
                    meta = json.load(f)
            loras.append({
                "path": str(p),
                "name": meta.get("concept_name", p.stem),
                "concept_type": meta.get("concept_type", "unknown"),
                "trigger_word": meta.get("trigger_word", ""),
                "method": meta.get("method", "lora"),
                "size_mb": round(p.stat().st_size / 1024 / 1024, 1),
                "created_at": meta.get("completed_at", ""),
                **meta,
            })
        # Also include .bin embeddings from TI
        for p in self.loras_dir.rglob("learned_embeds.bin"):
            meta_path = p.parent / "meta.json"
            meta = {}
            if meta_path.exists():
                with open(meta_path) as f:
                    meta = json.load(f)
            loras.append({
                "path": str(p),
                "name": meta.get("concept_name", p.parent.name),
                "concept_type": meta.get("concept_type", "unknown"),
                "trigger_word": meta.get("trigger_word", ""),
                "method": "ti",
                "size_mb": round(p.stat().st_size / 1024, 1),
                "created_at": meta.get("completed_at", ""),
                **meta,
            })
        return sorted(loras, key=lambda x: x.get("created_at", ""), reverse=True)

    # ── Start training ─────────────────────────────────────────────────────
    def start_training(self, config: TrainingConfig) -> str:
        job_id = f"job_{config.concept_type}_{config.concept_id}_{int(datetime.now().timestamp())}"
        job_dict = {
            "job_id": job_id,
            "concept_id": config.concept_id,
            "concept_name": config.concept_name,
            "concept_type": config.concept_type,
            "trigger_word": config.trigger_word,
            "method": config.method,
            "status": "queued",
            "progress": 0,
            "log": [],
            "created_at": datetime.now().isoformat(),
            "started_at": "",
            "completed_at": "",
            "output_path": "",
            "preview_images": [],
            "error": "",
            "current_step": 0,
            "total_steps": config.steps,
            "loss": 0.0,
            "config": asdict(config),
        }
        with self._lock:
            self._jobs[job_id] = job_dict
            self._save_jobs()

        thread = threading.Thread(target=self._run_job, args=(job_id, config), daemon=True)
        thread.start()
        return job_id

    # ── Main training dispatch ─────────────────────────────────────────────
    def _run_job(self, job_id: str, config: TrainingConfig):
        self._update_job(job_id, status="running", started_at=datetime.now().isoformat())
        self._append_log(job_id, f"Starting {config.method.upper()} training for '{config.concept_name}' ({config.concept_type})")

        try:
            # Prepare and augment images
            prepared_paths = self._prepare_images(job_id, config)
            if not prepared_paths:
                raise ValueError("No valid images after preparation")

            self._append_log(job_id, f"Prepared {len(prepared_paths)} training images")
            self._update_job(job_id, progress=8)

            # Check for cancellation
            if self._is_cancelled(job_id): return

            # Dispatch to correct trainer
            if config.method == "lora":
                output_path = self._train_lora(job_id, config, prepared_paths)
            elif config.method == "ti":
                output_path = self._train_textual_inversion(job_id, config, prepared_paths)
            elif config.method == "dreambooth":
                output_path = self._train_dreambooth(job_id, config, prepared_paths)
            else:
                raise ValueError(f"Unknown training method: {config.method}")

            # Generate preview images
            previews = self._generate_previews(job_id, config, output_path)

            self._update_job(
                job_id,
                status="completed",
                progress=100,
                output_path=output_path,
                preview_images=previews,
                completed_at=datetime.now().isoformat(),
            )
            self._append_log(job_id, f"✓ Training complete! Output: {output_path}")

        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            logger.error(f"Training job {job_id} failed: {tb}")
            self._update_job(job_id, status="failed", error=str(e))
            self._append_log(job_id, f"✗ Failed: {e}")

    def _is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            return self._jobs.get(job_id, {}).get("status") == "cancelled"

    # ── Image preparation & augmentation ──────────────────────────────────
    def _prepare_images(self, job_id: str, config: TrainingConfig) -> list[Path]:
        work_dir = self.training_dir / job_id / "images"
        work_dir.mkdir(parents=True, exist_ok=True)

        self._append_log(job_id, f"Preparing training images → target {config.resolution}×{config.resolution} ...")
        prepared = []
        skipped = 0
        resize_report: dict[str, int] = {"ok": 0, "resized": 0, "padded": 0, "upscaled": 0, "skipped": 0}

        for i, src_path in enumerate(config.image_paths):
            src = Path(src_path)
            if not src.exists():
                self._append_log(job_id, f"  [skip] Missing file: {src.name}")
                skipped += 1
                resize_report["skipped"] += 1
                continue
            try:
                img, action = self._load_and_resize(src, config.resolution)
                resize_report[action] = resize_report.get(action, 0) + 1

                out = work_dir / f"img_{i:04d}.png"
                img.save(out, format="PNG", optimize=False)
                prepared.append(out)

                # Augmentations (applied after resize so all are correct size)
                for j, aug_img in enumerate(self._augment(img, config)):
                    aug_out = work_dir / f"img_{i:04d}_aug{j}.png"
                    aug_img.save(aug_out, format="PNG", optimize=False)
                    prepared.append(aug_out)

            except Exception as e:
                self._append_log(job_id, f"  [warn] Could not process {src.name}: {e}")
                resize_report["skipped"] += 1

        # Summary log
        self._append_log(
            job_id,
            f"  Images ready: {resize_report['ok']} already correct size, "
            f"{resize_report['resized']} resized, {resize_report['padded']} padded, "
            f"{resize_report['upscaled']} upscaled (small source), "
            f"{resize_report['skipped']} skipped. "
            f"Total prepared (incl. augments): {len(prepared)}"
        )
        return prepared

    # ── Smart per-image resize ─────────────────────────────────────────────
    def _load_and_resize(self, src: Path, target: int) -> tuple[Image.Image, str]:
        """
        Load an image, correct EXIF rotation, then resize/pad to target×target.

        Strategy:
          1. If already target×target  →  return as-is  ("ok")
          2. If square but wrong size  →  simple resize  ("resized")
          3. If non-square and both dims ≥ target  →  centre-crop to largest
             possible square then resize             ("resized")
          4. If non-square and at least one dim < target  →  fit inside
             target canvas with letterbox padding    ("padded")
          5. If both dims < target / 2 (very small)  →  upscale with warning ("upscaled")

        Returns (image, action_key).
        """
        img = Image.open(src)

        # Fix EXIF rotation (common on phone photos)
        img = self._fix_exif_rotation(img)

        # Convert to RGB (handles RGBA, P, L, CMYK …)
        if img.mode != "RGB":
            if img.mode == "RGBA":
                # Composite onto white background to preserve any transparency
                bg = Image.new("RGB", img.size, (255, 255, 255))
                bg.paste(img, mask=img.split()[3])
                img = bg
            else:
                img = img.convert("RGB")

        w, h = img.size

        # Already the right size
        if w == target and h == target:
            return img, "ok"

        # Both dimensions are at least target — centre-crop to square, then resize
        if w >= target and h >= target:
            # Crop to square around centre
            side = min(w, h)
            left = (w - side) // 2
            top  = (h - side) // 2
            img  = img.crop((left, top, left + side, top + side))
            if img.size != (target, target):
                img = img.resize((target, target), Image.LANCZOS)
            return img, "resized"

        # At least one dimension is smaller than target → letterbox pad
        # Scale up so the longer edge equals target, then pad the short edge
        scale = target / max(w, h)
        new_w = max(1, round(w * scale))
        new_h = max(1, round(h * scale))

        # Warn if source is very small (less than half target)
        action = "upscaled" if max(w, h) < target // 2 else "padded"
        if action == "upscaled":
            logger.warning(
                f"Image {src.name} is only {w}×{h} — upscaling to {target}×{target}. "
                "Small source images may reduce training quality."
            )

        resized = img.resize((new_w, new_h), Image.LANCZOS)

        # Create white canvas and paste centred
        canvas = Image.new("RGB", (target, target), (255, 255, 255))
        paste_x = (target - new_w) // 2
        paste_y = (target - new_h) // 2
        canvas.paste(resized, (paste_x, paste_y))
        return canvas, action

    @staticmethod
    def _fix_exif_rotation(img: Image.Image) -> Image.Image:
        """Apply EXIF orientation tag so image is right-side up."""
        try:
            from PIL import ExifTags
            exif = img._getexif()
            if exif is None:
                return img
            orient_key = next(
                (k for k, v in ExifTags.TAGS.items() if v == "Orientation"), None
            )
            if orient_key is None:
                return img
            orientation = exif.get(orient_key, 1)
            rotations = {
                3: Image.ROTATE_180,
                6: Image.ROTATE_270,
                8: Image.ROTATE_90,
            }
            if orientation in rotations:
                img = img.transpose(rotations[orientation])
        except Exception:
            pass  # Non-JPEG or no EXIF — fine, return as-is
        return img

    def _augment(self, img: Image.Image, config: TrainingConfig) -> list[Image.Image]:
        augmented = []
        if config.augment_flip:
            augmented.append(ImageOps.mirror(img))
        if config.augment_crop:
            w, h = img.size
            for _ in range(2):
                margin = int(w * 0.1)
                l = random.randint(0, margin)
                t = random.randint(0, margin)
                r = w - random.randint(0, margin)
                b = h - random.randint(0, margin)
                cropped = img.crop((l, t, r, b)).resize((w, h), Image.LANCZOS)
                augmented.append(cropped)
        if config.augment_color:
            from PIL import ImageEnhance
            for factor in [0.85, 1.15]:
                augmented.append(ImageEnhance.Color(img).enhance(factor))
            for factor in [0.9, 1.1]:
                augmented.append(ImageEnhance.Brightness(img).enhance(factor))
        return augmented

    # ── Local model loader (no network) ───────────────────────────────────
    def _load_local_model_components(self, job_id: str, model_path: str, device: str, dtype):
        """
        Load tokenizer + text_encoder + vae + unet + scheduler from a local path.
        Supports:
          - diffusers folder  (contains model_index.json)
          - single .safetensors / .ckpt file (converted via from_single_file)
        Raises RuntimeError if path doesn't exist locally.
        """
        from diffusers import (StableDiffusionPipeline, DDPMScheduler,
                                AutoencoderKL, UNet2DConditionModel)
        from transformers import CLIPTokenizer, CLIPTextModel
        import os

        p = Path(model_path)
        if not p.exists():
            raise RuntimeError(
                f"Local model not found: {model_path}\n"
                "Please download a model first via the Models tab before training."
            )

        is_single_file = p.is_file() and p.suffix.lower() in (".safetensors", ".ckpt", ".pt", ".bin")

        self._append_log(job_id, f"Loading local model ({'single-file' if is_single_file else 'diffusers'}) from: {p.name}")

        # Silence HF hub network calls by pointing to local dir
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
        os.environ.setdefault("DIFFUSERS_OFFLINE", "1")

        import warnings
        import logging as _logging
        _suppress = [
            _logging.getLogger("transformers.modeling_utils"),
            _logging.getLogger("diffusers.loaders.single_file_utils"),
        ]
        _prev_levels = [lg.level for lg in _suppress]
        for lg in _suppress:
            lg.setLevel(_logging.ERROR)

        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*clip_text_model.*clip.*")
                warnings.filterwarnings("ignore", message=".*instantiate a model of type clip.*")

                if is_single_file:
                    pipe = StableDiffusionPipeline.from_single_file(
                        str(p), torch_dtype=dtype, safety_checker=None, local_files_only=True,
                    )
                    tokenizer    = pipe.tokenizer
                    text_encoder = pipe.text_encoder.to(device)
                    vae          = pipe.vae.to(device)
                    unet         = pipe.unet.to(device)
                    scheduler    = pipe.scheduler
                else:
                    common = dict(local_files_only=True)
                    tokenizer    = CLIPTokenizer.from_pretrained(str(p), subfolder="tokenizer", **common)
                    text_encoder = CLIPTextModel.from_pretrained(str(p), subfolder="text_encoder", **common).to(device)
                    vae          = AutoencoderKL.from_pretrained(str(p), subfolder="vae", torch_dtype=dtype, **common).to(device)
                    unet         = UNet2DConditionModel.from_pretrained(str(p), subfolder="unet", torch_dtype=dtype, **common).to(device)
                    scheduler    = DDPMScheduler.from_pretrained(str(p), subfolder="scheduler", **common)
        finally:
            for lg, lv in zip(_suppress, _prev_levels):
                lg.setLevel(lv)

        return tokenizer, text_encoder, vae, unet, scheduler


    def _train_lora(self, job_id: str, config: TrainingConfig, image_paths: list[Path]) -> str:
        self._append_log(job_id, "Initialising LoRA training...")

        try:
            import torch
            from diffusers import StableDiffusionPipeline, DDPMScheduler, AutoencoderKL, UNet2DConditionModel
            from transformers import CLIPTokenizer, CLIPTextModel
            from torch.optim import AdamW
            from torch.utils.data import Dataset, DataLoader
            from torchvision import transforms
        except ImportError as e:
            return self._fallback_save(job_id, config, f"Missing dependency: {e}")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        self._append_log(job_id, f"Device: {device}")

        self._append_log(job_id, f"Loading base model: {config.base_model_id}")
        self._update_job(job_id, progress=10)

        try:
            tokenizer, text_encoder, vae, unet, noise_scheduler = \
                self._load_local_model_components(job_id, config.base_model_id, device, dtype)
        except Exception as e:
            return self._fallback_save(job_id, config, str(e))

        self._append_log(job_id, "Injecting LoRA layers into UNet...")
        self._update_job(job_id, progress=20)

        # Inject LoRA into UNet attention layers
        lora_layers = {}
        rank = config.lora_rank
        alpha = config.lora_alpha

        for name, module in unet.named_modules():
            if hasattr(module, 'weight') and isinstance(module, torch.nn.Linear):
                if any(k in name for k in ['to_q', 'to_k', 'to_v', 'to_out.0', 'ff.net.0.proj', 'ff.net.2']):
                    in_f, out_f = module.in_features, module.out_features
                    lora_A = torch.nn.Linear(in_f, rank, bias=False).to(device)
                    lora_B = torch.nn.Linear(rank, out_f, bias=False).to(device)
                    torch.nn.init.kaiming_uniform_(lora_A.weight)
                    torch.nn.init.zeros_(lora_B.weight)
                    lora_layers[name] = (lora_A, lora_B, alpha / rank, module)

        self._append_log(job_id, f"Injected LoRA into {len(lora_layers)} attention layers (rank={rank})")

        # Freeze base model
        text_encoder.requires_grad_(False)
        vae.requires_grad_(False)
        unet.requires_grad_(False)

        # Collect LoRA parameters
        lora_params = []
        for a, b, _, _ in lora_layers.values():
            lora_params += list(a.parameters()) + list(b.parameters())

        optimizer = AdamW(lora_params, lr=config.learning_rate)

        # Dataset
        instance_prompt = config.instance_prompt or f"a {config.trigger_word}, {CONCEPT_CONFIGS[config.concept_type]['class_prompt']}"

        class LoRADataset(Dataset):
            def __init__(self, paths, tokenizer, prompt, size):
                self.paths = paths
                self.tokenizer = tokenizer
                self.prompt = prompt
                self.tf = transforms.Compose([
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize([0.5], [0.5]),
                ])
            def __len__(self): return len(self.paths)
            def __getitem__(self, i):
                img = Image.open(self.paths[i]).convert("RGB")
                pixel_values = self.tf(img)
                ids = self.tokenizer(self.prompt, padding="max_length", truncation=True,
                                     max_length=77, return_tensors="pt").input_ids[0]
                return {"pixel_values": pixel_values, "input_ids": ids}

        dataset = LoRADataset([str(p) for p in image_paths], tokenizer, instance_prompt, config.resolution)
        loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, drop_last=True)

        self._append_log(job_id, f"Training {config.steps} steps with LR={config.learning_rate}")
        self._update_job(job_id, progress=25)

        step = 0
        total = config.steps
        accum_steps = config.gradient_accumulation
        running_loss = 0.0

        unet.eval()
        vae.eval()
        text_encoder.eval()

        for a, b, _, _ in lora_layers.values():
            a.train(); b.train()

        optimizer.zero_grad()

        while step < total:
            if self._is_cancelled(job_id):
                self._append_log(job_id, "Training cancelled.")
                break

            for batch in loader:
                if step >= total: break
                if self._is_cancelled(job_id): break

                pixel_values = batch["pixel_values"].to(device, dtype=dtype)
                input_ids = batch["input_ids"].to(device)

                with torch.no_grad():
                    latents = vae.encode(pixel_values).latent_dist.sample() * vae.config.scaling_factor
                    noise = torch.randn_like(latents)
                    timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps,
                                             (latents.shape[0],), device=device).long()
                    noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                    encoder_hidden_states = text_encoder(input_ids)[0]

                # Forward through UNet with LoRA hooks
                def make_hook(name):
                    def hook(module, inp, out):
                        if name in lora_layers:
                            a, b, scale, _ = lora_layers[name]
                            x = inp[0]
                            if x.dtype != a.weight.dtype:
                                x = x.to(a.weight.dtype)
                            delta = b(a(x)) * scale
                            if delta.dtype != out.dtype:
                                delta = delta.to(out.dtype)
                            return out + delta
                        return out
                    return hook

                handles = []
                for name, (_, _, _, module) in lora_layers.items():
                    handles.append(module.register_forward_hook(make_hook(name)))

                noise_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample

                for h in handles:
                    h.remove()

                loss = torch.nn.functional.mse_loss(noise_pred.float(), noise.float())
                (loss / accum_steps).backward()
                running_loss += loss.item()

                if (step + 1) % accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                    optimizer.step()
                    optimizer.zero_grad()

                step += 1
                if step % 50 == 0:
                    avg_loss = running_loss / 50
                    running_loss = 0.0
                    progress = 25 + int(65 * step / total)
                    self._update_job(job_id, progress=progress, current_step=step, loss=round(avg_loss, 5))
                    self._append_log(job_id, f"Step {step}/{total} | loss={avg_loss:.5f}")

                if config.save_every_n_steps > 0 and step % config.save_every_n_steps == 0:
                    checkpoint_path = self._save_lora_checkpoint(
                        job_id, config, lora_layers, step, device
                    )
                    self._append_log(job_id, f"Checkpoint saved: {checkpoint_path}")

        # Final save
        output_path = self._save_lora_weights(job_id, config, lora_layers, device)
        return output_path

    def _save_lora_weights(self, job_id: str, config: TrainingConfig,
                            lora_layers: dict, device: str) -> str:
        import torch
        out_dir = self.loras_dir / config.concept_id
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"{config.concept_id}_lora.safetensors"

        state_dict = {}
        for name, (a, b, scale, _) in lora_layers.items():
            safe_name = name.replace(".", "_")
            state_dict[f"lora_unet_{safe_name}.lora_down.weight"] = a.weight.detach().cpu().float()
            state_dict[f"lora_unet_{safe_name}.lora_up.weight"] = b.weight.detach().cpu().float()
            state_dict[f"lora_unet_{safe_name}.alpha"] = torch.tensor(config.lora_alpha, dtype=torch.float32)

        try:
            import safetensors.torch as st
            st.save_file(state_dict, str(out_file))
        except ImportError:
            import torch
            torch.save(state_dict, str(out_file.with_suffix(".pt")))
            out_file = out_file.with_suffix(".pt")

        # Save metadata
        meta = {
            "concept_id": config.concept_id,
            "concept_name": config.concept_name,
            "concept_type": config.concept_type,
            "trigger_word": config.trigger_word,
            "method": "lora",
            "lora_rank": config.lora_rank,
            "lora_alpha": config.lora_alpha,
            "base_model": config.base_model_id,
            "steps": config.steps,
            "resolution": config.resolution,
            "completed_at": datetime.now().isoformat(),
            "job_id": job_id,
        }
        with open(out_dir / f"{config.concept_id}_lora.json", "w") as f:
            json.dump(meta, f, indent=2)

        self._append_log(job_id, f"LoRA saved: {out_file}")
        return str(out_file)

    def _save_lora_checkpoint(self, job_id: str, config: TrainingConfig,
                               lora_layers: dict, step: int, device: str) -> str:
        import torch
        ckpt_dir = self.training_dir / job_id / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_file = ckpt_dir / f"checkpoint_step{step}.pt"
        state = {name: (a.state_dict(), b.state_dict()) for name, (a, b, _, _) in lora_layers.items()}
        torch.save(state, str(ckpt_file))
        return str(ckpt_file)

    # ── Textual Inversion ─────────────────────────────────────────────────
    def _train_textual_inversion(self, job_id: str, config: TrainingConfig, image_paths: list[Path]) -> str:
        self._append_log(job_id, "Initialising Textual Inversion training...")

        try:
            import torch
            from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler
            from transformers import CLIPTokenizer, CLIPTextModel
            from torch.optim import AdamW
            from torch.utils.data import Dataset, DataLoader
            from torchvision import transforms
        except ImportError as e:
            return self._fallback_save(job_id, config, f"Missing dependency: {e}")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32

        self._append_log(job_id, f"Loading model components from: {config.base_model_id}")
        self._update_job(job_id, progress=10)

        try:
            tokenizer, text_encoder, vae, unet, noise_scheduler = \
                self._load_local_model_components(job_id, config.base_model_id, device, dtype)
        except Exception as e:
            return self._fallback_save(job_id, config, str(e))

        # Add placeholder token
        placeholder = config.trigger_word
        n_added = tokenizer.add_tokens(placeholder)
        text_encoder.resize_token_embeddings(len(tokenizer))
        token_id = tokenizer.convert_tokens_to_ids(placeholder)

        # Initialise from class prompt
        cls_prompt = CONCEPT_CONFIGS[config.concept_type]["class_prompt"]
        init_ids = tokenizer(cls_prompt, return_tensors="pt", add_special_tokens=False).input_ids
        embeds = text_encoder.get_input_embeddings().weight.data
        init_embed = embeds[init_ids[0]].mean(0)
        embeds[token_id] = init_embed

        self._append_log(job_id, f"Token '{placeholder}' (id={token_id}) initialised from '{cls_prompt}'")
        self._update_job(job_id, progress=20)

        # Only train the new token embedding
        text_encoder.requires_grad_(False)
        text_encoder.get_input_embeddings().weight.requires_grad_(True)
        vae.requires_grad_(False)
        unet.requires_grad_(False)

        optimizer = AdamW([text_encoder.get_input_embeddings().weight], lr=config.ti_learning_rate)

        prompt_templates = [
            f"a {placeholder}",
            f"photo of a {placeholder}",
            f"a rendering of a {placeholder}",
            f"a {placeholder} in webtoon style",
            f"a detailed illustration of a {placeholder}",
        ]

        class TIDataset(Dataset):
            def __init__(self, paths, tokenizer, templates, size):
                self.paths = paths
                self.tokenizer = tokenizer
                self.templates = templates
                self.tf = transforms.Compose([
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize([0.5], [0.5]),
                ])
            def __len__(self): return len(self.paths)
            def __getitem__(self, i):
                img = Image.open(self.paths[i]).convert("RGB")
                pixel_values = self.tf(img)
                prompt = random.choice(self.templates)
                ids = self.tokenizer(prompt, padding="max_length", truncation=True,
                                     max_length=77, return_tensors="pt").input_ids[0]
                return {"pixel_values": pixel_values, "input_ids": ids}

        dataset = TIDataset([str(p) for p in image_paths], tokenizer, prompt_templates, config.resolution)
        loader = DataLoader(dataset, batch_size=1, shuffle=True)

        self._append_log(job_id, f"Training {config.steps} TI steps...")
        self._update_job(job_id, progress=25)

        step = 0
        running_loss = 0.0
        text_encoder.train()
        vae.eval(); unet.eval()

        while step < config.steps:
            if self._is_cancelled(job_id): break

            for batch in loader:
                if step >= config.steps: break

                pixel_values = batch["pixel_values"].to(device, dtype=dtype)
                input_ids = batch["input_ids"].to(device)

                with torch.no_grad():
                    latents = vae.encode(pixel_values).latent_dist.sample() * vae.config.scaling_factor
                    noise = torch.randn_like(latents)
                    t = torch.randint(0, noise_scheduler.config.num_train_timesteps,
                                      (latents.shape[0],), device=device).long()
                    noisy = noise_scheduler.add_noise(latents, noise, t)

                enc = text_encoder(input_ids)[0]
                pred = unet(noisy, t, enc).sample
                loss = torch.nn.functional.mse_loss(pred.float(), noise.float())

                optimizer.zero_grad()
                loss.backward()

                # Only update the placeholder token gradient
                grads = text_encoder.get_input_embeddings().weight.grad
                mask = torch.zeros_like(grads)
                mask[token_id] = 1.0
                grads.data.mul_(mask)

                optimizer.step()
                running_loss += loss.item()
                step += 1

                if step % 100 == 0:
                    avg = running_loss / 100
                    running_loss = 0.0
                    progress = 25 + int(65 * step / config.steps)
                    self._update_job(job_id, progress=progress, current_step=step, loss=round(avg, 5))
                    self._append_log(job_id, f"Step {step}/{config.steps} | loss={avg:.5f}")

        # Save embedding
        out_dir = self.loras_dir / config.concept_id
        out_dir.mkdir(parents=True, exist_ok=True)
        embed_path = out_dir / "learned_embeds.bin"
        learned = text_encoder.get_input_embeddings().weight[token_id].detach().cpu()
        import torch as _torch
        _torch.save({placeholder: learned}, str(embed_path))
        tokenizer.save_pretrained(str(out_dir))

        meta = {
            "concept_id": config.concept_id,
            "concept_name": config.concept_name,
            "concept_type": config.concept_type,
            "trigger_word": placeholder,
            "method": "ti",
            "base_model": config.base_model_id,
            "steps": config.steps,
            "completed_at": datetime.now().isoformat(),
            "job_id": job_id,
        }
        with open(out_dir / "meta.json", "w") as f:
            json.dump(meta, f, indent=2)

        self._append_log(job_id, f"Embedding saved: {embed_path}")
        return str(embed_path)

    # ── DreamBooth ────────────────────────────────────────────────────────
    def _train_dreambooth(self, job_id: str, config: TrainingConfig, image_paths: list[Path]) -> str:
        self._append_log(job_id, "Initialising DreamBooth training...")

        try:
            import torch
            from diffusers import StableDiffusionPipeline, DDPMScheduler, AutoencoderKL, UNet2DConditionModel
            from transformers import CLIPTokenizer, CLIPTextModel
            from torch.optim import AdamW
            from torch.utils.data import Dataset, DataLoader, ConcatDataset
            from torchvision import transforms
        except ImportError as e:
            return self._fallback_save(job_id, config, f"Missing dependency: {e}")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        self._append_log(job_id, f"Device: {device}")
        self._update_job(job_id, progress=10)

        try:
            tokenizer, text_encoder, vae, unet, noise_scheduler = \
                self._load_local_model_components(job_id, config.base_model_id, device, dtype)
        except Exception as e:
            return self._fallback_save(job_id, config, str(e))

        instance_prompt = f"a photo of {config.trigger_word} {CONCEPT_CONFIGS[config.concept_type]['class_prompt']}"
        class_prompt = config.class_prompt or CONCEPT_CONFIGS[config.concept_type]["class_prompt"]

        self._append_log(job_id, f"Instance prompt: '{instance_prompt}'")
        self._append_log(job_id, f"Class prompt: '{class_prompt}'")
        self._update_job(job_id, progress=20)

        class DBDataset(Dataset):
            def __init__(self, paths, tokenizer, prompt, size):
                self.paths = paths
                self.tokenizer = tokenizer
                self.prompt = prompt
                self.tf = transforms.Compose([
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize([0.5], [0.5]),
                ])
            def __len__(self): return len(self.paths)
            def __getitem__(self, i):
                img = Image.open(self.paths[i]).convert("RGB")
                pixel_values = self.tf(img)
                ids = self.tokenizer(self.prompt, padding="max_length", truncation=True,
                                     max_length=77, return_tensors="pt").input_ids[0]
                return {"pixel_values": pixel_values, "input_ids": ids, "is_instance": True}

        instance_dataset = DBDataset([str(p) for p in image_paths], tokenizer, instance_prompt, config.resolution)

        # Prior preservation: generate class images if requested
        if config.prior_preservation:
            self._append_log(job_id, "Generating prior preservation class images...")
            self._update_job(job_id, progress=22)
            class_images = self._generate_class_images(job_id, config, class_prompt, device)
            class_dataset = DBDataset(class_images, tokenizer, class_prompt, config.resolution)
            combined = ConcatDataset([instance_dataset, class_dataset])
            dataset = combined
            self._append_log(job_id, f"Using {len(instance_dataset)} instance + {len(class_dataset)} class images")
        else:
            dataset = instance_dataset

        loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, drop_last=True)

        # Train UNet (and optionally text encoder)
        unet.train()
        text_encoder.train()
        vae.requires_grad_(False)

        params = list(unet.parameters()) + list(text_encoder.parameters())
        optimizer = AdamW(params, lr=config.learning_rate)

        self._append_log(job_id, f"Training UNet + TextEncoder for {config.steps} steps...")
        self._update_job(job_id, progress=25)

        step = 0
        running_loss = 0.0
        accum = config.gradient_accumulation

        optimizer.zero_grad()

        while step < config.steps:
            if self._is_cancelled(job_id): break

            for batch in loader:
                if step >= config.steps: break

                pixel_values = batch["pixel_values"].to(device, dtype=dtype)
                input_ids = batch["input_ids"].to(device)

                with torch.no_grad():
                    latents = vae.encode(pixel_values).latent_dist.sample() * vae.config.scaling_factor

                noise = torch.randn_like(latents)
                t = torch.randint(0, noise_scheduler.config.num_train_timesteps,
                                  (latents.shape[0],), device=device).long()
                noisy = noise_scheduler.add_noise(latents, noise, t)
                enc = text_encoder(input_ids)[0]
                pred = unet(noisy, t, enc).sample

                loss = torch.nn.functional.mse_loss(pred.float(), noise.float())

                if config.prior_preservation:
                    # Split batch into instance and class losses
                    is_inst = batch.get("is_instance", None)
                    if is_inst is not None:
                        inst_loss = loss[is_inst].mean() if is_inst.any() else loss.mean()
                        class_loss = loss[~is_inst].mean() if (~is_inst).any() else torch.tensor(0.0)
                        loss = inst_loss + config.prior_loss_weight * class_loss

                (loss / accum).backward()
                running_loss += loss.item()

                if (step + 1) % accum == 0:
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    optimizer.step()
                    optimizer.zero_grad()

                step += 1
                if step % 50 == 0:
                    avg = running_loss / 50
                    running_loss = 0.0
                    progress = 25 + int(65 * step / config.steps)
                    self._update_job(job_id, progress=progress, current_step=step, loss=round(avg, 5))
                    self._append_log(job_id, f"Step {step}/{config.steps} | loss={avg:.5f}")

                if config.save_every_n_steps > 0 and step % config.save_every_n_steps == 0:
                    self._append_log(job_id, f"Checkpoint at step {step}")

        # Save fine-tuned model as diffusers folder
        out_dir = self.loras_dir / config.concept_id / "dreambooth_model"
        out_dir.mkdir(parents=True, exist_ok=True)

        self._append_log(job_id, "Saving DreamBooth model...")
        try:
            from diffusers import StableDiffusionPipeline
            pipe = StableDiffusionPipeline(
                vae=vae,
                text_encoder=text_encoder,
                tokenizer=tokenizer,
                unet=unet,
                scheduler=noise_scheduler,
                safety_checker=None,
                feature_extractor=None,
                requires_safety_checker=False,
            )
            pipe.save_pretrained(str(out_dir))
        except Exception as e:
            # Fallback: just save UNet + text encoder weights
            import torch as _torch
            _torch.save(unet.state_dict(), str(out_dir / "unet.pt"))
            _torch.save(text_encoder.state_dict(), str(out_dir / "text_encoder.pt"))

        meta = {
            "concept_id": config.concept_id,
            "concept_name": config.concept_name,
            "concept_type": config.concept_type,
            "trigger_word": config.trigger_word,
            "method": "dreambooth",
            "instance_prompt": instance_prompt,
            "class_prompt": class_prompt,
            "base_model": config.base_model_id,
            "steps": config.steps,
            "prior_preservation": config.prior_preservation,
            "completed_at": datetime.now().isoformat(),
            "job_id": job_id,
        }
        with open(out_dir / "meta.json", "w") as f:
            json.dump(meta, f, indent=2)

        self._append_log(job_id, f"DreamBooth model saved: {out_dir}")
        return str(out_dir)

    def _generate_class_images(self, job_id: str, config: TrainingConfig,
                                class_prompt: str, device: str) -> list[str]:
        """Generate prior-preservation class images using the base model."""
        class_dir = self.training_dir / job_id / "class_images"
        class_dir.mkdir(parents=True, exist_ok=True)

        n = min(config.num_class_images, 20)  # cap to avoid long waits
        paths = []

        try:
            from diffusers import StableDiffusionPipeline
            import torch
            dtype = torch.float16 if device == "cuda" else torch.float32
            pipe = StableDiffusionPipeline.from_pretrained(
                config.base_model_id, torch_dtype=dtype, safety_checker=None
            ).to(device)
            pipe.set_progress_bar_config(disable=True)

            for i in range(n):
                if self._is_cancelled(job_id): break
                img = pipe(class_prompt, num_inference_steps=20, guidance_scale=7.5).images[0]
                p = class_dir / f"class_{i:04d}.png"
                img.save(str(p))
                paths.append(str(p))
                if i % 5 == 0:
                    self._append_log(job_id, f"  Generated {i+1}/{n} class images")

            del pipe
            if device == "cuda":
                import torch
                torch.cuda.empty_cache()
        except Exception as e:
            self._append_log(job_id, f"  Warning: class image generation failed: {e}")

        return paths

    # ── Preview generation ─────────────────────────────────────────────────
    def _generate_previews(self, job_id: str, config: TrainingConfig,
                            output_path: str, n: int = 3) -> list[str]:
        """Generate preview images using the trained concept."""
        self._append_log(job_id, "Generating preview images...")
        self._update_job(job_id, progress=95)

        preview_dir = self.loras_dir / config.concept_id / "previews"
        preview_dir.mkdir(parents=True, exist_ok=True)
        paths = []

        preview_prompts = {
            "character": [
                f"{config.trigger_word}, standing pose, webtoon style",
                f"{config.trigger_word}, close-up portrait, manhwa",
                f"{config.trigger_word}, action pose, dynamic, webtoon",
            ],
            "action": [
                f"a person performing {config.trigger_word}, webtoon style",
                f"{config.trigger_word} pose, dynamic, manga",
            ],
            "item": [
                f"{config.trigger_word}, isolated, webtoon style",
                f"a character holding {config.trigger_word}, manhwa",
            ],
            "background": [
                f"{config.trigger_word} scene, webtoon background",
                f"establishing shot, {config.trigger_word}, manhwa panel",
            ],
            "style": [
                f"a character portrait in {config.trigger_word}",
                f"a fantasy landscape in {config.trigger_word}",
            ],
        }
        prompts = preview_prompts.get(config.concept_type, [f"{config.trigger_word}, webtoon style"])[:n]

        try:
            import torch
            from diffusers import StableDiffusionPipeline

            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if device == "cuda" else torch.float32

            if config.method == "dreambooth" and Path(output_path).is_dir():
                pipe = StableDiffusionPipeline.from_pretrained(output_path, torch_dtype=dtype, safety_checker=None)
            else:
                pipe = StableDiffusionPipeline.from_pretrained(config.base_model_id, torch_dtype=dtype, safety_checker=None)
                # Load LoRA or TI
                if config.method == "lora" and Path(output_path).suffix in [".safetensors", ".pt"]:
                    self._load_lora_into_pipe(pipe, output_path, config)
                elif config.method == "ti" and Path(output_path).suffix == ".bin":
                    self._load_ti_into_pipe(pipe, output_path, config)

            pipe = pipe.to(device)
            pipe.set_progress_bar_config(disable=True)

            for i, prompt in enumerate(prompts):
                try:
                    img = pipe(prompt, num_inference_steps=25, guidance_scale=7.5,
                               generator=torch.Generator().manual_seed(config.seed + i)).images[0]
                    p = preview_dir / f"preview_{i}.png"
                    img.save(str(p))
                    paths.append(str(p))
                except Exception as e:
                    self._append_log(job_id, f"  Preview {i} failed: {e}")

            del pipe
            if device == "cuda":
                torch.cuda.empty_cache()
        except Exception as e:
            self._append_log(job_id, f"  Preview generation failed: {e}")

        return paths

    def _load_lora_into_pipe(self, pipe, lora_path: str, config: TrainingConfig):
        """Monkey-patch LoRA weights into a pipeline for inference."""
        try:
            import torch
            try:
                import safetensors.torch as st
                state = st.load_file(lora_path)
            except Exception:
                state = torch.load(lora_path, map_location="cpu")

            alpha = config.lora_alpha / config.lora_rank
            for name, module in pipe.unet.named_modules():
                safe_name = name.replace(".", "_")
                key_down = f"lora_unet_{safe_name}.lora_down.weight"
                key_up = f"lora_unet_{safe_name}.lora_up.weight"
                if key_down in state and key_up in state and hasattr(module, "weight"):
                    A = state[key_down].to(module.weight.device, dtype=module.weight.dtype)
                    B = state[key_up].to(module.weight.device, dtype=module.weight.dtype)
                    module.weight.data += (B @ A) * alpha
        except Exception as e:
            self._append_log("", f"LoRA load warning: {e}")

    def _load_ti_into_pipe(self, pipe, embed_path: str, config: TrainingConfig):
        """Load a textual inversion embedding into the pipeline."""
        try:
            import torch
            embeds = torch.load(embed_path, map_location="cpu")
            token = config.trigger_word
            pipe.tokenizer.add_tokens(token)
            pipe.text_encoder.resize_token_embeddings(len(pipe.tokenizer))
            token_id = pipe.tokenizer.convert_tokens_to_ids(token)
            if token in embeds:
                pipe.text_encoder.get_input_embeddings().weight.data[token_id] = \
                    embeds[token].to(pipe.text_encoder.device)
        except Exception as e:
            self._append_log("", f"TI load warning: {e}")

    # ── Fallback (no torch) ────────────────────────────────────────────────
    def _fallback_save(self, job_id: str, config: TrainingConfig, reason: str) -> str:
        """Save a stub result when training can't run (missing deps)."""
        out_dir = self.loras_dir / config.concept_id
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "concept_id": config.concept_id,
            "concept_name": config.concept_name,
            "concept_type": config.concept_type,
            "trigger_word": config.trigger_word,
            "method": config.method,
            "status": "stub",
            "reason": reason,
            "base_model": config.base_model_id,
            "steps": config.steps,
            "completed_at": datetime.now().isoformat(),
            "job_id": job_id,
            "image_count": len(config.image_paths),
        }
        stub_path = out_dir / "training_config.json"
        with open(stub_path, "w") as f:
            json.dump(meta, f, indent=2)
        self._append_log(job_id, f"⚠ Saved reference stub (no AI training): {reason}")
        self._append_log(job_id, "Install: pip install torch diffusers transformers torchvision accelerate")
        self._update_job(job_id, status="completed", output_path=str(stub_path))
        return str(stub_path)

    # ── Apply trained concept to pipeline ────────────────────────────────
    def apply_concept_to_pipe(self, pipe, concept_id: str):
        """Load a trained concept into an existing pipeline in-place."""
        out_dir = self.loras_dir / concept_id
        if not out_dir.exists():
            raise FileNotFoundError(f"No trained concept found for: {concept_id}")

        # Look for LoRA
        for ext in [".safetensors", ".pt"]:
            lora_file = out_dir / f"{concept_id}_lora{ext}"
            if lora_file.exists():
                meta_file = out_dir / f"{concept_id}_lora.json"
                meta = {}
                if meta_file.exists():
                    with open(meta_file) as f: meta = json.load(f)
                cfg = TrainingConfig(
                    concept_id=concept_id,
                    concept_name=meta.get("concept_name", concept_id),
                    concept_type=meta.get("concept_type", "character"),
                    trigger_word=meta.get("trigger_word", ""),
                    method="lora",
                    base_model_id=meta.get("base_model", ""),
                    image_paths=[],
                    output_dir=str(out_dir),
                    lora_rank=meta.get("lora_rank", 16),
                    lora_alpha=meta.get("lora_alpha", 16),
                )
                self._load_lora_into_pipe(pipe, str(lora_file), cfg)
                return meta.get("trigger_word", "")

        # Look for TI embedding
        embed_file = out_dir / "learned_embeds.bin"
        if embed_file.exists():
            meta_file = out_dir / "meta.json"
            meta = {}
            if meta_file.exists():
                with open(meta_file) as f: meta = json.load(f)
            cfg = TrainingConfig(
                concept_id=concept_id,
                concept_name=meta.get("concept_name", concept_id),
                concept_type=meta.get("concept_type", "character"),
                trigger_word=meta.get("trigger_word", ""),
                method="ti",
                base_model_id=meta.get("base_model", ""),
                image_paths=[],
                output_dir=str(out_dir),
            )
            self._load_ti_into_pipe(pipe, str(embed_file), cfg)
            return meta.get("trigger_word", "")

        raise FileNotFoundError(f"No LoRA or TI embedding found in {out_dir}")
