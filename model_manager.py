"""
Webtoon Studio — Model Manager
Handles downloading, importing, and managing Stable Diffusion models locally.

Supports:
  - Hugging Face Hub repos (diffusers format)
  - CivitAI model downloads (via direct URL or API)
  - Local .safetensors / .ckpt files
  - GGUF quantized models (where compatible)
  - Model metadata, previews, and disk-space tracking
"""

import os
import json
import shutil
import hashlib
import threading
import requests
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)

# ─── Curated model catalogue ─────────────────────────────────────────────────
# These are freely downloadable, webtoon/anime-optimised models.
CATALOGUE = [
    {
        "id": "anything-v3",
        "name": "Anything V3.1",
        "author": "Linaqruf",
        "style": "Anime / Webtoon",
        "description": "The classic anime model. Excellent flat colours, clean lines, great for webtoon panels.",
        "hf_repo": "Linaqruf/anything-v3-1",
        "size_gb": 2.1,
        "recommended": True,
        "tags": ["anime", "webtoon", "flat-color"],
        "preview_url": "https://huggingface.co/Linaqruf/anything-v3-1/resolve/main/samples/sample1.png",
        "license": "CreativeML Open RAIL-M",
        "civitai_id": None,
    },
    {
        "id": "counterfeit-v25",
        "name": "Counterfeit V2.5",
        "author": "gsdf",
        "style": "Clean Anime",
        "description": "Very clean ink lines, pastel palette, great for manhwa/webtoon character consistency.",
        "hf_repo": "gsdf/Counterfeit-V2.5",
        "size_gb": 2.0,
        "recommended": True,
        "tags": ["anime", "manhwa", "clean-lines"],
        "preview_url": None,
        "license": "CreativeML Open RAIL-M",
        "civitai_id": "4468",
    },
    {
        "id": "anything-v5",
        "name": "Anything V5",
        "author": "stablediffusionapi",
        "style": "Anime / Webtoon",
        "description": "Higher quality successor to V3. Better anatomny, richer shading.",
        "hf_repo": "stablediffusionapi/anything-v5",
        "size_gb": 2.2,
        "recommended": False,
        "tags": ["anime", "webtoon"],
        "preview_url": None,
        "license": "CreativeML Open RAIL-M",
        "civitai_id": "9409",
    },
    {
        "id": "pastel-dream",
        "name": "Anime Pastel Dream",
        "author": "Ojimi",
        "style": "Soft Pastel",
        "description": "Dreamy, soft pastel aesthetic. Great for slice-of-life webtoon vibes.",
        "hf_repo": "Ojimi/anime-pastel-dream",
        "size_gb": 2.0,
        "recommended": False,
        "tags": ["pastel", "soft", "anime"],
        "preview_url": None,
        "license": "CreativeML Open RAIL-M",
        "civitai_id": None,
    },
    {
        "id": "waifu-diffusion",
        "name": "Waifu Diffusion 1.4",
        "author": "hakurei",
        "style": "Classic Anime",
        "description": "Reliable anime model, fast inference. Good for character sprites.",
        "hf_repo": "hakurei/waifu-diffusion",
        "size_gb": 2.1,
        "recommended": False,
        "tags": ["anime", "character"],
        "preview_url": None,
        "license": "CreativeML Open RAIL-M",
        "civitai_id": None,
    },
    {
        "id": "meinamix",
        "name": "MeinaMix V11",
        "author": "Meina",
        "style": "Anime / Illustrative",
        "description": "Highly detailed anime illustrations. Rich colours and fine detail ideal for key visual scenes.",
        "hf_repo": None,
        "size_gb": 2.0,
        "recommended": True,
        "tags": ["anime", "detailed", "illustration"],
        "preview_url": None,
        "license": "CreativeML Open RAIL-M",
        "civitai_id": "7240",
        "civitai_download_url": "https://civitai.com/api/download/models/119057",
    },
    {
        "id": "dreamshaper-8",
        "name": "DreamShaper 8",
        "author": "Lykon",
        "style": "Semi-realistic / Anime",
        "description": "Versatile model, handles both realistic and anime styles. Great for backgrounds.",
        "hf_repo": "Lykon/dreamshaper-8",
        "size_gb": 2.1,
        "recommended": False,
        "tags": ["versatile", "background", "semi-real"],
        "preview_url": None,
        "license": "CreativeML Open RAIL-M",
        "civitai_id": "4384",
    },
    {
        "id": "sd15-base",
        "name": "Stable Diffusion 1.5",
        "author": "RunwayML",
        "style": "General Purpose",
        "description": "The foundational SD 1.5 model. Use with anime LoRAs for custom webtoon styles.",
        "hf_repo": "runwayml/stable-diffusion-v1-5",
        "size_gb": 4.3,
        "recommended": False,
        "tags": ["base", "general", "lora-compatible"],
        "preview_url": None,
        "license": "CreativeML Open RAIL-M",
        "civitai_id": None,
    },
]


class ModelManager:
    def __init__(self, models_dir: Path, data_dir: Path):
        self.models_dir = models_dir
        self.data_dir = data_dir
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.registry_path = data_dir / "model_registry.json"
        self.download_jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    # ── Registry ──────────────────────────────────────────────────────────
    def load_registry(self) -> list[dict]:
        if self.registry_path.exists():
            with open(self.registry_path) as f:
                return json.load(f)
        return []

    def save_registry(self, registry: list[dict]):
        with open(self.registry_path, "w") as f:
            json.dump(registry, f, indent=2)

    def get_model_entry(self, model_id: str) -> Optional[dict]:
        return next((m for m in self.load_registry() if m["id"] == model_id), None)

    def upsert_model(self, entry: dict):
        registry = self.load_registry()
        idx = next((i for i, m in enumerate(registry) if m["id"] == entry["id"]), None)
        if idx is not None:
            registry[idx] = entry
        else:
            registry.append(entry)
        self.save_registry(registry)

    def delete_model(self, model_id: str) -> bool:
        entry = self.get_model_entry(model_id)
        if not entry:
            return False

        model_path = Path(entry.get("local_path", ""))
        if model_path.exists():
            if model_path.is_dir():
                shutil.rmtree(model_path)
            else:
                model_path.unlink()

        registry = [m for m in self.load_registry() if m["id"] != model_id]
        self.save_registry(registry)
        return True

    # ── Catalogue ─────────────────────────────────────────────────────────
    def get_catalogue_with_status(self) -> list[dict]:
        registry = self.load_registry()
        registered_ids = {m["id"] for m in registry}
        result = []

        for cat in CATALOGUE:
            entry = {**cat}
            if cat["id"] in registered_ids:
                reg = next(m for m in registry if m["id"] == cat["id"])
                entry["status"] = reg.get("status", "unknown")
                entry["local_path"] = reg.get("local_path")
                entry["downloaded_at"] = reg.get("downloaded_at")
                entry["disk_size_mb"] = reg.get("disk_size_mb")
            else:
                entry["status"] = "not_downloaded"
                entry["local_path"] = None
            result.append(entry)

        # Also include user-added local models not in catalogue
        for reg in registry:
            if not any(c["id"] == reg["id"] for c in CATALOGUE):
                result.append(reg)

        return result

    # ── Download: Hugging Face ─────────────────────────────────────────────
    def download_hf_model(self, model_id: str, hf_repo: str, hf_token: str = None,
                          job_id: str = None) -> str:
        """
        Download a Hugging Face diffusers model to local disk.
        Returns local path on success.
        """
        from huggingface_hub import snapshot_download

        dest = self.models_dir / "hf" / model_id
        dest.mkdir(parents=True, exist_ok=True)

        def progress(step, desc):
            self._update_job(job_id, step, desc)

        progress(5, f"Connecting to Hugging Face: {hf_repo}")

        try:
            ignore_patterns = ["*.msgpack", "flax_model*", "tf_model*", "*.h5",
                                "rust_model*", "*.ot", "coreml*"]
            kwargs = dict(
                repo_id=hf_repo,
                local_dir=str(dest),
                ignore_patterns=ignore_patterns,
            )
            if hf_token:
                kwargs["token"] = hf_token

            progress(10, "Downloading model files (this may take a while)...")

            # huggingface_hub ≥0.17 uses local_dir; older uses cache_dir
            try:
                snapshot_download(**kwargs)
            except TypeError:
                kwargs.pop("local_dir")
                kwargs["cache_dir"] = str(dest)
                snapshot_download(**kwargs)

            progress(90, "Finalising download...")

            size_mb = self._dir_size_mb(dest)
            entry = {
                "id": model_id,
                "name": model_id,
                "hf_repo": hf_repo,
                "local_path": str(dest),
                "model_format": "diffusers",
                "status": "ready",
                "downloaded_at": datetime.now().isoformat(),
                "disk_size_mb": size_mb,
                "source": "huggingface",
            }
            self.upsert_model(entry)
            progress(100, f"Download complete! ({size_mb:.0f} MB)")
            return str(dest)

        except Exception as e:
            self._update_job(job_id, -1, f"Download failed: {e}")
            raise

    # ── Download: Direct URL (.safetensors / .ckpt) ───────────────────────
    def download_single_file(self, model_id: str, url: str, filename: str = None,
                              hf_token: str = None, job_id: str = None) -> str:
        """
        Download a single .safetensors or .ckpt file from a URL.
        """
        dest_dir = self.models_dir / "ckpt"
        dest_dir.mkdir(parents=True, exist_ok=True)

        if not filename:
            filename = url.split("?")[0].split("/")[-1]
            if not filename.endswith((".safetensors", ".ckpt", ".bin")):
                filename += ".safetensors"

        dest_file = dest_dir / filename
        headers = {}
        if hf_token and "huggingface.co" in url:
            headers["Authorization"] = f"Bearer {hf_token}"

        self._update_job(job_id, 5, f"Starting download: {filename}")

        try:
            with requests.get(url, stream=True, headers=headers, timeout=30) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))
                downloaded = 0
                chunk_size = 1024 * 1024  # 1MB chunks

                with open(dest_file, "wb") as f:
                    for chunk in r.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)
                            if total:
                                pct = int(10 + 80 * downloaded / total)
                                mb = downloaded / 1024 / 1024
                                total_mb = total / 1024 / 1024
                                self._update_job(job_id, pct, f"Downloading: {mb:.0f} / {total_mb:.0f} MB")

            size_mb = dest_file.stat().st_size / 1024 / 1024
            self._update_job(job_id, 95, "Registering model...")

            entry = {
                "id": model_id,
                "name": filename.replace(".safetensors", "").replace(".ckpt", ""),
                "local_path": str(dest_file),
                "model_format": "single_file",
                "file_ext": dest_file.suffix,
                "status": "ready",
                "downloaded_at": datetime.now().isoformat(),
                "disk_size_mb": size_mb,
                "source": "url",
                "source_url": url,
            }
            self.upsert_model(entry)
            self._update_job(job_id, 100, f"Done! ({size_mb:.0f} MB)")
            return str(dest_file)

        except Exception as e:
            if dest_file.exists():
                dest_file.unlink()
            self._update_job(job_id, -1, f"Download failed: {e}")
            raise

    # ── Import: Local file ────────────────────────────────────────────────
    def import_local_file(self, src_path: str, model_id: str = None,
                          model_name: str = None, copy: bool = False) -> dict:
        """
        Register an existing local .safetensors/.ckpt/diffusers folder.
        If copy=True, copies the file into the managed models directory.
        """
        src = Path(src_path)
        if not src.exists():
            raise FileNotFoundError(f"Path does not exist: {src_path}")

        model_id = model_id or hashlib.md5(src_path.encode()).hexdigest()[:12]
        model_name = model_name or src.stem

        if src.is_dir():
            # Diffusers format folder
            if copy:
                dest = self.models_dir / "hf" / model_id
                shutil.copytree(str(src), str(dest))
                local_path = str(dest)
            else:
                local_path = str(src)
            fmt = "diffusers"
            size_mb = self._dir_size_mb(Path(local_path))
        else:
            if copy:
                dest_dir = self.models_dir / "ckpt"
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest = dest_dir / src.name
                shutil.copy2(str(src), str(dest))
                local_path = str(dest)
            else:
                local_path = str(src)
            fmt = "single_file"
            size_mb = src.stat().st_size / 1024 / 1024

        entry = {
            "id": model_id,
            "name": model_name,
            "local_path": local_path,
            "model_format": fmt,
            "file_ext": Path(local_path).suffix if not src.is_dir() else None,
            "status": "ready",
            "imported_at": datetime.now().isoformat(),
            "disk_size_mb": size_mb,
            "source": "local",
            "original_path": str(src),
        }
        self.upsert_model(entry)
        return entry

    # ── Load pipeline from local model ────────────────────────────────────
    @staticmethod
    def detect_arch(local_path: str) -> str:
        """
        Detect whether a model is SD 1.x/2.x or SDXL.
        Returns 'sdxl' or 'sd'.
        """
        import json as _json
        p = Path(local_path)

        # Diffusers folder: check model_index.json
        idx = p / "model_index.json"
        if idx.exists():
            try:
                meta = _json.loads(idx.read_text())
                cls = meta.get("_class_name", "")
                if "XL" in cls or "xl" in cls.lower():
                    return "sdxl"
            except Exception:
                pass
            # Also check UNet config for SDXL addition_embed_type
            unet_cfg = p / "unet" / "config.json"
            if unet_cfg.exists():
                try:
                    cfg = _json.loads(unet_cfg.read_text())
                    if cfg.get("addition_embed_type") == "text_time":
                        return "sdxl"
                except Exception:
                    pass

        # Single file: check file size heuristic (SDXL base is ~6.5 GB)
        if p.is_file():
            size_gb = p.stat().st_size / 1e9
            if size_gb > 5.0:
                return "sdxl"

        return "sd"

    def load_pipeline(self, model_id: str, use_gpu: bool = True,
                      dtype_override=None):
        """
        Load the correct pipeline class (SD 1.x or SDXL) from a registered local model.
        Handles both diffusers folder format and single .safetensors/.ckpt files.
        """
        from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline
        import torch

        entry = self.get_model_entry(model_id)
        if not entry:
            raise ValueError(f"Model '{model_id}' not found in registry")

        device = "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu"
        dtype = dtype_override or (torch.float16 if device == "cuda" else torch.float32)
        local_path = entry["local_path"]

        # Detect or use cached arch
        arch = entry.get("arch") or self.detect_arch(local_path)
        if not entry.get("arch"):
            # Cache it so we don't re-detect next time
            try:
                registry = self.load_registry()
                for m in registry:
                    if m["id"] == model_id:
                        m["arch"] = arch
                self.save_registry(registry)
            except Exception:
                pass

        logger.info(f"Loading model '{model_id}' ({arch.upper()}) from {local_path} on {device}")

        is_single = entry.get("model_format") == "single_file"
        common = dict(torch_dtype=dtype, safety_checker=None)
        if arch == "sdxl":
            common.pop("safety_checker", None)  # SDXL pipeline has no safety_checker param
            PipelineClass = StableDiffusionXLPipeline
        else:
            PipelineClass = StableDiffusionPipeline

        # Suppress the noisy "clip_text_model → clip" type-mismatch warning that
        # diffusers emits for every SDXL load — it is cosmetic and does not affect output.
        import warnings
        import logging as _logging
        _transformers_logger = _logging.getLogger("transformers.modeling_utils")
        _diffusers_logger    = _logging.getLogger("diffusers.loaders.single_file_utils")
        _prev_t = _transformers_logger.level
        _prev_d = _diffusers_logger.level
        _transformers_logger.setLevel(_logging.ERROR)
        _diffusers_logger.setLevel(_logging.ERROR)

        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=".*clip_text_model.*clip.*not supported.*",
                )
                warnings.filterwarnings(
                    "ignore",
                    message=".*instantiate a model of type clip.*",
                )
                if is_single:
                    pipe = PipelineClass.from_single_file(local_path, **common,
                                                           local_files_only=True)
                else:
                    pipe = PipelineClass.from_pretrained(local_path, **common,
                                                          local_files_only=True)
        finally:
            _transformers_logger.setLevel(_prev_t)
            _diffusers_logger.setLevel(_prev_d)

        pipe = pipe.to(device)

        # Attention slicing hurts quality on CUDA (causes subtle seam artifacts).
        # Only enable on CPU where it's needed for memory reasons.
        if device == "cpu":
            pipe.enable_attention_slicing()

        if device == "cuda":
            try:
                pipe.enable_xformers_memory_efficient_attention()
                logger.info("xformers memory-efficient attention enabled")
            except Exception:
                pass

        # Store arch on pipe for callers to inspect
        pipe._webtoon_arch = arch
        return pipe

    # ── Job tracking ──────────────────────────────────────────────────────
    def start_download_job(self, job_id: str, model_id: str, description: str):
        with self._lock:
            self.download_jobs[job_id] = {
                "id": job_id,
                "model_id": model_id,
                "description": description,
                "status": "running",
                "progress": 0,
                "message": "Starting...",
                "error": None,
                "started_at": datetime.now().isoformat(),
            }

    def _update_job(self, job_id: str, progress: int, message: str):
        if not job_id:
            return
        with self._lock:
            if job_id in self.download_jobs:
                job = self.download_jobs[job_id]
                if progress < 0:
                    job["status"] = "failed"
                    job["error"] = message
                elif progress >= 100:
                    job["status"] = "completed"
                    job["progress"] = 100
                else:
                    job["progress"] = progress
                job["message"] = message
                job["updated_at"] = datetime.now().isoformat()

    def get_job(self, job_id: str) -> Optional[dict]:
        with self._lock:
            return dict(self.download_jobs.get(job_id, {}))

    def list_jobs(self) -> list[dict]:
        with self._lock:
            return [dict(j) for j in self.download_jobs.values()]

    # ── Disk usage ────────────────────────────────────────────────────────
    def disk_usage(self) -> dict:
        total_mb = self._dir_size_mb(self.models_dir)
        registry = self.load_registry()
        by_model = {m["id"]: m.get("disk_size_mb", 0) for m in registry}
        return {
            "total_mb": total_mb,
            "total_gb": round(total_mb / 1024, 2),
            "by_model": by_model,
            "model_count": len(registry),
        }

    def _dir_size_mb(self, path: Path) -> float:
        if not path.exists():
            return 0.0
        total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        return total / 1024 / 1024

    # ── Verify model integrity ─────────────────────────────────────────────
    def verify_model(self, model_id: str) -> dict:
        entry = self.get_model_entry(model_id)
        if not entry:
            return {"ok": False, "error": "Not in registry"}

        path = Path(entry["local_path"])
        if not path.exists():
            return {"ok": False, "error": "Files missing from disk"}

        if entry.get("model_format") == "diffusers":
            required = ["model_index.json"]
            missing = [r for r in required if not (path / r).exists()]
            if missing:
                return {"ok": False, "error": f"Missing: {missing}"}
        else:
            if not path.is_file():
                return {"ok": False, "error": "Single file not found"}

        return {"ok": True, "size_mb": self._dir_size_mb(path)}
