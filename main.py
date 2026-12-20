import io
import json
import secrets
import shutil
import sqlite3
import threading
import time
import uuid
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal
import torch
import torch.nn.functional as F
import numpy as np
from fastapi import FastAPI, BackgroundTasks, UploadFile, File, Form, HTTPException
from pydantic import BaseModel, Field
from PIL import Image, ImageOps
import os

import matplotlib
matplotlib.use('Agg') # 必须在引入 pyplot 之前强制切换后端
import matplotlib.pyplot as plt
from matplotlib import font_manager

for _font_path in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"):
    if os.path.exists(_font_path):
        font_manager.fontManager.addfont(_font_path)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
from fastapi.responses import Response
from concurrent.futures import ThreadPoolExecutor
from sklearn.manifold import MDS
from scipy.cluster.hierarchy import dendrogram, linkage, set_link_color_palette
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path
try:
    import networkx as nx
except ImportError:  # Keep the rest of the inference service usable without the graph extra.
    nx = None

import base64
from collections import OrderedDict, defaultdict

from database import (
    insert_taxonomy, get_image_count_by_tax, insert_image_record,
    get_taxonomy_records, delete_taxonomy_cascade, get_all_image_records,
    get_all_cluster_prototypes, get_image_record, get_image_records_by_tax,
    get_image_records_page, get_taxonomy_records_with_counts,
    delete_image_record, get_database_overview, get_recent_operations,
    log_operation, DB_PATH, IMG_DIR
)

from database import init_db, get_all_prototypes
from models import EMBEDDING_DIM, TemperamentOmicsNet, score_with_component_reranking
from dataset import val_transforms
from engine import diagnose_attention, rebuild_prototypes, run_training_loop
from manifold_interpreter import manifold_interpreter
from model_package import (
    MAX_PACKAGE_BYTES,
    ModelPackageError,
    build_model_package,
    inspect_model_package,
    merge_catalog,
    write_bytes_atomic,
)
from segmentation import segmentation_engine
from appearance import (
    generate_appearances,
    generate_species_appearances,
    load_appearance_model,
    run_appearance_training,
)
from process_lock import ProcessFileLock
from typical_appearance import discover_typical_modes
from unsupervised_phenotype import (
    build_ssl_index,
    create_ssl_report,
    load_ssl_index,
    load_ssl_model,
    run_ssl_training,
)
from standard_phenotype import (
    measure_display_metrics,
    score_display_suitability,
    silhouette_probability_image,
    standardized_specimen_image,
)
from typical_synthesizer import synthesize_mode_typical_appearance

HAS_SEGMENTATION_MODELS = segmentation_engine.available

app = FastAPI(title="Haworthia OMICS Inference & Training Engine")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = str(Path(os.getenv("HAWORTHIA_MODEL_PATH", "model_base.pth")).expanduser())
CHKPT_BASE_PATH = str(
    Path(os.getenv("HAWORTHIA_CHECKPOINT_PATH", "checkpoint_base.pth")).expanduser()
)
APPEARANCE_MODEL_PATH = str(
    Path(
        os.getenv(
            "HAWORTHIA_APPEARANCE_MODEL_PATH",
            "appearance_multimodal_model.pth",
        )
    ).expanduser()
)
APPEARANCE_CHECKPOINT_PATH = str(
    Path(
        os.getenv(
            "HAWORTHIA_APPEARANCE_CHECKPOINT_PATH",
            "appearance_multimodal_checkpoint.pth",
        )
    ).expanduser()
)
SSL_MODEL_PATH = str(
    Path(
        os.getenv("HAWORTHIA_SSL_MODEL_PATH", "phenotype_ssl_model.pth")
    ).expanduser()
)
SSL_CHECKPOINT_PATH = str(
    Path(
        os.getenv(
            "HAWORTHIA_SSL_CHECKPOINT_PATH",
            "phenotype_ssl_checkpoint.pth",
        )
    ).expanduser()
)
SSL_INDEX_PATH = str(
    Path(
        os.getenv("HAWORTHIA_SSL_INDEX_PATH", "phenotype_ssl_index.pth")
    ).expanduser()
)
RUNTIME_DIR = Path(os.getenv("HAWORTHIA_RUNTIME_DIR", ".haworthia_runtime")).expanduser()
APPEARANCE_STATE_PATH = RUNTIME_DIR / "appearance_multimodal_training.json"
SSL_STATE_PATH = RUNTIME_DIR / "phenotype_ssl_training.json"
RESEGMENT_STATE_PATH = RUNTIME_DIR / "resegment_checkpoint.json"
MODEL_IMPORT_TOKEN = secrets.token_urlsafe(32)

backend_instance_lock = ProcessFileLock(RUNTIME_DIR / "backend.lock")
appearance_state_file_lock = threading.Lock()
ssl_state_file_lock = threading.Lock()
resegment_state_file_lock = threading.Lock()

gpu_lock = threading.Lock()
typical_feature_cache_lock = threading.Lock()
typical_feature_cache = OrderedDict()
TYPICAL_FEATURE_CACHE_LIMIT = 64
training_state = {
    "is_training": False,
    "current_epoch": 0,
    "total_epochs": 0,
    "loss": 0.0,
    "status": "idle",
    "message": ""
}
maintenance_state = {
    "is_running": False,
    "status": "idle",
    "message": "",
}
segmentation_state = {
    "is_running": False,
    "stop_requested": False,
    "status": "idle",
    "message": "",
    "current": 0,
    "total": 0,
    "processed": 0,
    "recovered": 0,
    "failed": 0,
    "backup_path": "",
    "eta_seconds": None,
}
appearance_state = {
    "is_training": False,
    "current_epoch": 0,
    "total_epochs": 0,
    "loss": 0.0,
    "rgb_loss": 0.0,
    "alpha_loss": 0.0,
    "multiscale_loss": 0.0,
    "detail_loss": 0.0,
    "dice_loss": 0.0,
    "edge_loss": 0.0,
    "kl_loss": 0.0,
    "learning_rate": 0.0,
    "beta": 0.0,
    "status": "idle",
    "message": "",
    "sample_count": 0,
    "taxon_count": 0,
    "mode_count": 0,
    "mode_preparation_current": 0,
    "mode_preparation_total": 0,
    "quality_summary": {},
}
ssl_state = {
    "is_running": False,
    "is_training": False,
    "is_indexing": False,
    "current_epoch": 0,
    "total_epochs": 0,
    "loss": 0.0,
    "invariance_loss": 0.0,
    "redundancy_loss": 0.0,
    "patch_loss": 0.0,
    "patch_variance_loss": 0.0,
    "patch_covariance_loss": 0.0,
    "mask_loss": 0.0,
    "learning_rate": 0.0,
    "status": "idle",
    "message": "",
    "sample_count": 0,
    "taxon_count": 0,
    "resolution": 224,
    "index_current": 0,
    "index_total": 0,
    "quality_summary": {},
}

model = None
model_weights_loaded = False
appearance_model = None
appearance_bundle = None
appearance_model_loaded = False
ssl_model = None
ssl_bundle = None
ssl_model_loaded = False
ssl_index = None


def _persist_ssl_state():
    payload = {
        **dict(ssl_state),
        "pid": os.getpid(),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    with ssl_state_file_lock:
        SSL_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(payload, ensure_ascii=False, indent=2)
        for attempt in range(4):
            temporary = SSL_STATE_PATH.with_name(
                SSL_STATE_PATH.name
                + f".{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp"
            )
            try:
                temporary.write_text(serialized, encoding="utf-8")
                os.replace(temporary, SSL_STATE_PATH)
                return True
            except OSError:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
                if attempt < 3:
                    time.sleep(0.05 * (attempt + 1))
        return False


def _restore_ssl_state():
    if not SSL_STATE_PATH.is_file():
        return False
    try:
        saved = json.loads(SSL_STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    for key in ssl_state:
        if key in saved:
            ssl_state[key] = saved[key]
    if ssl_state.get("status") in ("running", "queued", "indexing"):
        ssl_state.update({
            "is_running": False,
            "is_training": False,
            "is_indexing": False,
            "status": "interrupted",
            "message": (
                "计算引擎曾在无监督任务期间退出。训练断点和已完成索引均保持不变。"
            ),
        })
        _persist_ssl_state()
    return True


def _persist_appearance_state():
    payload = {
        **dict(appearance_state),
        "pid": os.getpid(),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    with appearance_state_file_lock:
        APPEARANCE_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(payload, ensure_ascii=False, indent=2)
        for attempt in range(4):
            temporary = APPEARANCE_STATE_PATH.with_name(
                APPEARANCE_STATE_PATH.name
                + f".{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp"
            )
            try:
                temporary.write_text(serialized, encoding="utf-8")
                os.replace(temporary, APPEARANCE_STATE_PATH)
                return True
            except OSError:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
                if attempt < 3:
                    time.sleep(0.05 * (attempt + 1))
        # Progress persistence is diagnostic. A transient Windows file lock
        # must never terminate a healthy GPU training task.
        return False


def _restore_appearance_state():
    if not APPEARANCE_STATE_PATH.is_file():
        return False
    try:
        saved = json.loads(APPEARANCE_STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    for key in appearance_state:
        if key in saved:
            appearance_state[key] = saved[key]
    if appearance_state.get("status") in ("running", "queued"):
        appearance_state.update({
            "is_training": False,
            "status": "interrupted",
            "message": (
                "计算引擎曾在训练期间退出。已保留最近断点，"
                "请选择从最近断点续训。"
            ),
        })
        _persist_appearance_state()
    elif (
        appearance_state.get("status") == "stopped"
        and int(appearance_state.get("current_epoch", 0)) == 0
        and not Path(APPEARANCE_CHECKPOINT_PATH).is_file()
    ):
        appearance_state["message"] = (
            "任务已在进入首轮训练前安全停止；未创建断点或成品模型。"
        )
        _persist_appearance_state()
    return True


def _recover_appearance_state_from_artifacts():
    model_path = Path(APPEARANCE_MODEL_PATH)
    checkpoint_path = Path(APPEARANCE_CHECKPOINT_PATH)
    if not model_path.is_file() and not checkpoint_path.is_file():
        return

    recovered = {}
    if appearance_bundle:
        trained_epochs = int(appearance_bundle.get("trained_epochs", 0))
        recovered.update({
            "current_epoch": trained_epochs,
            "total_epochs": trained_epochs,
            "sample_count": int(appearance_bundle.get("sample_count", 0)),
            "taxon_count": len(appearance_bundle.get("catalog", [])),
            "quality_summary": appearance_bundle.get("quality_summary", {}),
            "status": "completed",
            "mode_count": len(appearance_bundle.get("mode_catalog", [])),
            "message": f"已加载训练完成的 {trained_epochs} 代多模式生成器。",
        })
        history = appearance_bundle.get("history", [])
        if history:
            recovered.update(history[-1])

    checkpoint_is_newer = checkpoint_path.is_file() and (
        not model_path.is_file()
        or checkpoint_path.stat().st_mtime > model_path.stat().st_mtime
    )
    if checkpoint_is_newer:
        try:
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=True
            )
            checkpoint_epoch = int(checkpoint.get("epoch", -1)) + 1
            recovered.update({
                "current_epoch": checkpoint_epoch,
                "total_epochs": int(checkpoint.get("target_epochs", 0)),
                "sample_count": int(checkpoint.get("sample_count", 0)),
                "taxon_count": len(checkpoint.get("catalog", [])),
                "mode_count": len(
                    checkpoint.get("mode_manifest", {}).get("modes", [])
                ),
                "quality_summary": checkpoint.get("quality_summary", {}),
                "status": "interrupted",
                "message": (
                    f"发现更新的未完成断点（已完成 {checkpoint_epoch} 代）。"
                    "当前成品模型保持不变，可选择从最近断点续训。"
                ),
            })
            history = checkpoint.get("history", [])
            if history:
                recovered.update({
                    key: value
                    for key, value in history[-1].items()
                    if key != "epoch"
                })
        except Exception:
            pass

    appearance_state.update(recovered)
    appearance_state["is_training"] = False
    _persist_appearance_state()


def _start_worker(target, *args):
    worker = threading.Thread(target=target, args=args, daemon=True)
    worker.start()
    return worker


def remove_background(image, mode="adaptive", sensitivity=70, return_metrics=False):
    if not HAS_SEGMENTATION_MODELS:
        raise RuntimeError(
            "缺少 ONNX Runtime 或分割模型 isnet-general-use.onnx、u2net.onnx。"
        )
    result, metrics = segmentation_engine.segment(image, mode, sensitivity)
    return (result, metrics) if return_metrics else result


def black_composite(image):
    rgba = image.convert("RGBA")
    output = Image.new("RGB", rgba.size, (0, 0, 0))
    output.paste(rgba.convert("RGB"), mask=rgba.getchannel("A"))
    return output


def checker_composite(image):
    rgba = image.convert("RGBA")
    width, height = rgba.size
    yy, xx = np.indices((height, width))
    checker = ((xx // 16 + yy // 16) % 2) * 35 + 180
    background = np.stack([checker, checker, checker], axis=-1).astype(np.uint8)
    output = Image.fromarray(background, mode="RGB")
    output.paste(rgba.convert("RGB"), mask=rgba.getchannel("A"))
    return output


def encode_preview(image, checker=False, size=220):
    preview = checker_composite(image) if checker else image.convert("RGB")
    preview = ImageOps.contain(preview, (size, size))
    canvas = Image.new("RGB", (size, size), (28, 28, 28))
    offset = ((size - preview.width) // 2, (size - preview.height) // 2)
    canvas.paste(preview, offset)
    buffer = io.BytesIO()
    canvas.save(buffer, format="JPEG", quality=86)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _open_rgb_with_exif(source) -> Image.Image:
    """Decode an image path or byte payload, apply EXIF orientation transpose, and return RGB."""
    try:
        src_obj = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
        with Image.open(src_obj) as raw_img:
            return ImageOps.exif_transpose(raw_img).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"无法解析图像文件：{exc}") from exc


@lru_cache(maxsize=1024)
def _cached_original_preview(path, modified_ns):
    del modified_ns
    with Image.open(path) as image:
        return encode_preview(ImageOps.exif_transpose(image))


@lru_cache(maxsize=1024)
def _cached_segment_preview(path, modified_ns, sensitivity):
    del modified_ns
    with Image.open(path) as image:
        rgba = image.convert("RGBA")
        metrics = segmentation_engine.analyze_alpha(
            rgba.getchannel("A"), sensitivity
        )
        return encode_preview(rgba, checker=True), metrics


def _clear_preview_cache():
    _cached_original_preview.cache_clear()
    _cached_segment_preview.cache_clear()


def _record_operation(*args, **kwargs):
    """Keep audit logging from turning a completed image operation into an API error."""
    try:
        return log_operation(*args, **kwargs)
    except sqlite3.Error:
        return None


@app.on_event("startup")
def startup_event():
    if not backend_instance_lock.acquire():
        raise RuntimeError(
            "Another Haworthia OMICS backend is already running for this workspace."
        )
    init_db()
    global model, model_weights_loaded
    global appearance_model, appearance_bundle, appearance_model_loaded
    global ssl_model, ssl_bundle, ssl_model_loaded, ssl_index
    state_restored = _restore_appearance_state()
    ssl_state_restored = _restore_ssl_state()
    Path(MODEL_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(CHKPT_BASE_PATH).parent.mkdir(parents=True, exist_ok=True)
    model = TemperamentOmicsNet().to(DEVICE)
    if os.path.exists(MODEL_PATH):
        try:
            model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
            model_weights_loaded = True
        except Exception:
            model_weights_loaded = False
            training_state["message"] = (
                "检测到磁盘上的旧版模型权重与当前DINOv2双路架构不兼容，"
                "请在表型模型训练页重新训练（开训前会自动备份旧模型与数据库）。"
            )
    else:
        model_weights_loaded = False
    model.eval()

    try:
        appearance_model, appearance_bundle = load_appearance_model(
            APPEARANCE_MODEL_PATH, DEVICE
        )
        appearance_model_loaded = appearance_model is not None
    except Exception as exc:
        appearance_model = None
        appearance_bundle = None
        appearance_model_loaded = False
        appearance_state.update({
            "status": "failed",
            "message": f"多模式生成器加载失败：{exc}",
        })
    if not state_restored:
        _recover_appearance_state_from_artifacts()

    try:
        ssl_model, ssl_bundle = load_ssl_model(SSL_MODEL_PATH, "cpu")
        ssl_model_loaded = ssl_model is not None
    except Exception as exc:
        ssl_model = None
        ssl_bundle = None
        ssl_model_loaded = False
        ssl_state.update({
            "status": "failed",
            "message": f"无监督共性编码器加载失败：{exc}",
        })
    try:
        ssl_index = load_ssl_index(SSL_INDEX_PATH)
    except Exception as exc:
        ssl_index = None
        ssl_state.update({
            "status": "failed",
            "message": f"无监督图库索引加载失败：{exc}",
        })
    if not ssl_state_restored and ssl_bundle:
        ssl_state.update({
            "current_epoch": int(ssl_bundle.get("trained_epochs", 0)),
            "total_epochs": int(ssl_bundle.get("trained_epochs", 0)),
            "sample_count": int(ssl_bundle.get("sample_count", 0)),
            "taxon_count": int(ssl_bundle.get("taxon_count", 0)),
            "resolution": int(ssl_bundle.get("resolution", 224)),
            "status": "completed",
            "message": "已加载无监督共性编码器。",
        })
        _persist_ssl_state()


@app.on_event("shutdown")
def shutdown_event():
    backend_instance_lock.release()


def require_trained_model():
    if model is None or not model_weights_loaded:
        raise HTTPException(
            status_code=409,
            detail="尚无已完成训练的模型。请先导入数据并完成训练，或配置 HAWORTHIA_MODEL_PATH。",
        )


def require_segmentation_models():
    if not HAS_SEGMENTATION_MODELS:
        raise HTTPException(
            status_code=503,
            detail=(
                "分割功能不可用。请安装 onnxruntime，并在 U2NET_HOME 中放置 "
                "isnet-general-use.onnx 和 u2net.onnx。"
            ),
        )


def _validate_model_state(model_bytes):
    try:
        state = torch.load(io.BytesIO(model_bytes), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ModelPackageError("模型权重无法用安全模式读取。") from exc
    if not isinstance(state, dict) or not state:
        raise ModelPackageError("模型权重不是兼容的 state_dict。")

    expected = model.state_dict()
    if set(state) != set(expected):
        raise ModelPackageError("模型权重的参数名称与当前程序不兼容。")
    for name, expected_tensor in expected.items():
        value = state[name]
        if not isinstance(value, torch.Tensor):
            raise ModelPackageError(f"模型参数不是张量：{name}")
        if value.shape != expected_tensor.shape or value.dtype != expected_tensor.dtype:
            raise ModelPackageError(f"模型参数形状或类型不兼容：{name}")
    return state


def _backup_database(source_path, target_path):
    source = sqlite3.connect(source_path)
    target = sqlite3.connect(target_path)
    try:
        source.backup(target)
    finally:
        target.close()
        source.close()


def _restore_database(backup_path, target_path):
    source = sqlite3.connect(backup_path)
    target = sqlite3.connect(target_path)
    try:
        source.backup(target)
    finally:
        target.close()
        source.close()


class TrainRequest(BaseModel):
    epochs: int = Field(default=120, ge=1, le=1000)
    alpha: float = Field(default=0.0, ge=0.0, le=0.5)
    p_classes: int = Field(default=16, ge=2, le=128)
    k_instances: int = Field(default=4, ge=2, le=16)
    resume: bool = False
    reset_model: bool = False
    max_lambda_orth: float = Field(default=0.02, ge=0.0, le=0.2)
    lambda_tv: float = Field(default=0.05, ge=0.0, le=0.5)
    lambda_entropy: float = Field(default=0.05, ge=0.0, le=0.5)
    target_attention_entropy: float = Field(default=0.55, ge=0.0, le=1.0)
    prototypes_per_taxon: int = Field(default=0, ge=0, le=12)
    quality_aware: bool = True
    polymorphic_tau: float = Field(default=0.15, ge=0.0, le=0.6)
    neighbor_fraction: float = Field(default=0.35, ge=0.0, le=0.5)


class AppearanceTrainRequest(BaseModel):
    epochs: int = Field(default=160, ge=1, le=500)
    batch_size: int = Field(default=32, ge=4, le=128)
    learning_rate: float = Field(default=2e-4, ge=1e-5, le=2e-3)
    beta: float = Field(default=0.001, ge=0.0, le=0.1)
    resolution: int = Field(default=128, ge=64, le=256, multiple_of=16)
    latent_dim: int = Field(default=64, ge=16, le=256)
    resume: bool = False


class SSLTrainRequest(BaseModel):
    epochs: int = Field(default=120, ge=1, le=500)
    batch_size: int = Field(default=32, ge=8, le=128)
    learning_rate: float = Field(default=3e-4, ge=1e-5, le=2e-3)
    resolution: int = Field(default=224, ge=128, le=320, multiple_of=32)
    resume: bool = False


class SSLIndexRequest(BaseModel):
    batch_size: int = Field(default=32, ge=8, le=128)


class PrototypeRequest(BaseModel):
    prototypes_per_taxon: int = Field(default=0, ge=0, le=12)


class SnapshotRequest(BaseModel):
    include_images: bool = False


class ResegmentRequest(BaseModel):
    mode: Literal["strict", "adaptive", "lenient"] = "adaptive"
    sensitivity: int = Field(default=70, ge=0, le=100)
    scope: Literal["suspicious", "all"] = "suspicious"
    backup_existing: bool = True
    resume: bool = False


class SegmentationRestoreRequest(BaseModel):
    backup_path: str


class IndividualResegmentRequest(BaseModel):
    mode: Literal["strict", "adaptive", "lenient"] = "adaptive"
    sensitivity: int = Field(default=70, ge=0, le=100)


def background_training_task(req: TrainRequest):
    global model, training_state, model_weights_loaded
    if not gpu_lock.acquire(blocking=False):
        training_state.update({
            "is_training": False, "status": "failed", "message": "GPU 已被锁定"
        })
        return

    try:
        need_legacy_backup = (not model_weights_loaded) and os.path.exists(MODEL_PATH)
        if (req.reset_model and not req.resume) or need_legacy_backup:
            tag = "legacy_before_dinov2" if need_legacy_backup else "before_reset"
            backup_dir = Path("backups") / f"{tag}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            if os.path.exists(MODEL_PATH) or os.path.exists(CHKPT_BASE_PATH):
                backup_dir.mkdir(parents=True, exist_ok=True)
                if os.path.exists(MODEL_PATH):
                    shutil.copy2(MODEL_PATH, backup_dir / Path(MODEL_PATH).name)
                if os.path.exists(CHKPT_BASE_PATH):
                    shutil.copy2(CHKPT_BASE_PATH, backup_dir / Path(CHKPT_BASE_PATH).name)
                if os.path.exists(DB_PATH):
                    _backup_database(DB_PATH, str(backup_dir / Path(DB_PATH).name))
            if req.reset_model and not req.resume:
                model = TemperamentOmicsNet().to(DEVICE)
                model_weights_loaded = False

        training_state.update({
            "total_epochs": req.epochs,
            "current_epoch": 0,
            "status": "running",
            "message": "对比表型模型训练进行中..."
        })

        # 将新参数透传至计算引擎
        completed = run_training_loop(
            model=model,
            device=DEVICE,
            state_bus=training_state,
            target_epochs=req.epochs,
            alpha_target=req.alpha,
            p_classes=req.p_classes,
            k_instances=req.k_instances,
            resume=req.resume,
            model_path=MODEL_PATH,
            chkpt_path=CHKPT_BASE_PATH,
            max_lambda_orth=req.max_lambda_orth,
            lambda_tv=req.lambda_tv,
            lambda_entropy=req.lambda_entropy,
            target_attention_entropy=req.target_attention_entropy,
            prototypes_per_taxon=req.prototypes_per_taxon,
            quality_aware=req.quality_aware,
            polymorphic_tau=req.polymorphic_tau,
            neighbor_fraction=req.neighbor_fraction,
        )
        if completed:
            model_weights_loaded = True
        training_state["status"] = "completed" if completed else "stopped"
    except Exception as e:
        training_state.update({"status": "failed", "message": str(e)})
    finally:
        model.eval()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        training_state["is_training"] = False
        gpu_lock.release()

@app.post("/api/train/start")
def start_training(req: TrainRequest):
    if (
        training_state["is_training"]
        or appearance_state["is_training"]
        or ssl_state["is_running"]
        or maintenance_state["is_running"]
        or segmentation_state["is_running"]
    ):
        raise HTTPException(status_code=400, detail="训练流正在运行。")
    training_state.update({"is_training": True, "status": "queued", "message": "训练任务排队中..."})
    _start_worker(background_training_task, req)
    return {"message": "GPU 训练指令已下达"}


@app.get("/api/train/status")
def get_status():
    return {
        **training_state,
        "model_weights_loaded": bool(model_weights_loaded),
        "checkpoint_available": Path(CHKPT_BASE_PATH).is_file(),
    }


def background_appearance_training(req: AppearanceTrainRequest):
    global appearance_model, appearance_bundle, appearance_model_loaded
    if not gpu_lock.acquire(blocking=False):
        appearance_state.update({
            "is_training": False,
            "status": "failed",
            "message": "GPU 已被其他任务锁定。",
        })
        _persist_appearance_state()
        return

    try:
        appearance_state.update({
            "is_training": True,
            "current_epoch": 0,
            "total_epochs": req.epochs,
            "status": "running",
            "message": "正在用当前表型模型自动发现各变种的数据模式...",
        })
        _persist_appearance_state()
        mode_manifest = _build_appearance_mode_manifest(
            state_bus=appearance_state,
            progress_callback=_persist_appearance_state,
        )
        trained_model, trained_bundle, completed = run_appearance_training(
            device=DEVICE,
            state_bus=appearance_state,
            target_epochs=req.epochs,
            batch_size=req.batch_size,
            learning_rate=req.learning_rate,
            beta=req.beta,
            resolution=req.resolution,
            latent_dim=req.latent_dim,
            resume=req.resume,
            model_path=APPEARANCE_MODEL_PATH,
            checkpoint_path=APPEARANCE_CHECKPOINT_PATH,
            db_path=DB_PATH,
            quality_aware=True,
            mode_manifest=mode_manifest,
            progress_callback=_persist_appearance_state,
        )
        if completed:
            appearance_model = trained_model
            appearance_bundle = trained_bundle
            appearance_model_loaded = True
            appearance_state.update({
                "status": "completed",
                "message": "多模式生成器训练完成，各变种模式中心已保存。",
            })
        else:
            appearance_state["status"] = "stopped"
    except Exception as exc:
        appearance_state.update({"status": "failed", "message": str(exc)})
    finally:
        if appearance_model is not None:
            appearance_model.eval()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        appearance_state["is_training"] = False
        _persist_appearance_state()
        gpu_lock.release()


@app.post("/api/appearance/train/start")
def start_appearance_training(
        req: AppearanceTrainRequest,
):
    if (
        appearance_state["is_training"]
        or training_state["is_training"]
        or ssl_state["is_running"]
        or maintenance_state["is_running"]
        or segmentation_state["is_running"]
    ):
        raise HTTPException(status_code=409, detail="已有训练或维护任务正在运行。")
    require_trained_model()
    appearance_state.update({
        "is_training": True,
        "status": "queued",
        "message": "多模式生成器训练任务排队中...",
        "total_epochs": req.epochs,
    })
    _persist_appearance_state()
    _start_worker(background_appearance_training, req)
    return {"message": "多模式生成器训练任务已启动。"}


@app.post("/api/appearance/train/stop")
def stop_appearance_training():
    if appearance_state["is_training"]:
        appearance_state["is_training"] = False
        _persist_appearance_state()
        return {"message": "已发送安全停止信号；当前批次结束后保存断点。"}
    return {"message": "当前没有多模式生成器训练任务。"}


@app.get("/api/appearance/status")
def get_appearance_status():
    metadata = {}
    if appearance_bundle:
        history = appearance_bundle.get("history", [])
        finite_history = all(
            np.isfinite(value)
            for row in history
            for value in row.values()
            if isinstance(value, (int, float))
        )
        metadata = {
            "trained_at": appearance_bundle.get("trained_at"),
            "trained_epochs": appearance_bundle.get("trained_epochs", 0),
            "sample_count": appearance_bundle.get("sample_count", 0),
            "taxon_count": len(appearance_bundle.get("catalog", [])),
            "mode_count": len(appearance_bundle.get("mode_catalog", [])),
            "resolution": appearance_bundle.get("config", {}).get("resolution"),
            "latent_dim": appearance_bundle.get("config", {}).get("latent_dim"),
            "quality_summary": appearance_bundle.get("quality_summary", {}),
            "loss_history_finite": finite_history,
            "format_version": appearance_bundle.get("format_version"),
            "method": "mode_conditioned_contour_first_vae",
        }
    return {
        **appearance_state,
        "device": str(DEVICE),
        "model_loaded": bool(appearance_model_loaded),
        "checkpoint_available": Path(APPEARANCE_CHECKPOINT_PATH).is_file(),
        "model_file": _model_file_info(APPEARANCE_MODEL_PATH),
        "checkpoint_file": _model_file_info(APPEARANCE_CHECKPOINT_PATH),
        "metadata": metadata,
        "state_updated_at": (
            datetime.fromtimestamp(APPEARANCE_STATE_PATH.stat().st_mtime).isoformat(
                timespec="seconds"
            )
            if APPEARANCE_STATE_PATH.is_file() else None
        ),
    }


@app.get("/api/appearance/catalog")
def get_appearance_catalog():
    if not appearance_model_loaded or not appearance_bundle:
        return []
    return appearance_bundle.get("catalog", [])


def _background_ssl_index(batch_size=32):
    global ssl_index
    if ssl_model is None:
        raise RuntimeError("尚无可用的无监督共性编码器。")
    ssl_state.update({
        "is_indexing": True,
        "status": "indexing",
        "index_current": 0,
        "index_total": 0,
        "message": "正在准备无监督图库索引...",
    })
    _persist_ssl_state()
    new_index = build_ssl_index(
        ssl_model,
        DEVICE,
        SSL_INDEX_PATH,
        db_path=DB_PATH,
        resolution=int(ssl_bundle.get("resolution", 224)),
        batch_size=int(batch_size),
        state_bus=ssl_state,
        progress_callback=_persist_ssl_state,
    )
    ssl_index = new_index
    ssl_state.update({
        "sample_count": len(new_index.get("records", [])),
        "taxon_count": len(new_index.get("catalog", [])),
        "status": "completed",
        "message": "无监督编码器与图库索引已就绪。",
    })


def background_ssl_training(req: SSLTrainRequest):
    global ssl_model, ssl_bundle, ssl_model_loaded
    if not gpu_lock.acquire(blocking=False):
        ssl_state.update({
            "is_running": False,
            "is_training": False,
            "status": "failed",
            "message": "GPU 已被其他任务锁定。",
        })
        _persist_ssl_state()
        return
    try:
        ssl_state.update({
            "is_running": True,
            "is_training": True,
            "is_indexing": False,
            "current_epoch": 0,
            "total_epochs": req.epochs,
            "status": "running",
            "message": "无监督共性编码器正在初始化...",
        })
        _persist_ssl_state()
        trained_model, trained_bundle, completed = run_ssl_training(
            device=DEVICE,
            state_bus=ssl_state,
            target_epochs=req.epochs,
            batch_size=req.batch_size,
            learning_rate=req.learning_rate,
            model_path=SSL_MODEL_PATH,
            checkpoint_path=SSL_CHECKPOINT_PATH,
            db_path=DB_PATH,
            resolution=req.resolution,
            resume=req.resume,
            progress_callback=_persist_ssl_state,
        )
        if completed:
            ssl_model = trained_model
            ssl_bundle = trained_bundle
            ssl_model_loaded = True
            ssl_state["is_training"] = False
            _background_ssl_index(batch_size=req.batch_size)
        else:
            ssl_state.update({
                "status": "stopped",
                "message": "无监督训练已安全停止，最近断点已保存。",
            })
    except Exception as exc:
        ssl_state.update({"status": "failed", "message": str(exc)})
    finally:
        if ssl_model is not None:
            ssl_model.eval().cpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ssl_state.update({
            "is_running": False,
            "is_training": False,
            "is_indexing": False,
        })
        _persist_ssl_state()
        gpu_lock.release()


def background_ssl_index(req: SSLIndexRequest):
    if not gpu_lock.acquire(blocking=False):
        ssl_state.update({
            "is_running": False,
            "is_indexing": False,
            "status": "failed",
            "message": "GPU 已被其他任务锁定。",
        })
        _persist_ssl_state()
        return
    try:
        ssl_state.update({
            "is_running": True,
            "is_training": False,
            "is_indexing": True,
        })
        _background_ssl_index(batch_size=req.batch_size)
    except Exception as exc:
        ssl_state.update({"status": "failed", "message": str(exc)})
    finally:
        if ssl_model is not None:
            ssl_model.eval().cpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ssl_state.update({"is_running": False, "is_indexing": False})
        _persist_ssl_state()
        gpu_lock.release()


@app.post("/api/ssl/train/start")
def start_ssl_training(req: SSLTrainRequest):
    if (
        ssl_state["is_running"]
        or training_state["is_training"]
        or appearance_state["is_training"]
        or maintenance_state["is_running"]
        or segmentation_state["is_running"]
    ):
        raise HTTPException(status_code=409, detail="已有训练或维护任务正在运行。")
    ssl_state.update({
        "is_running": True,
        "is_training": True,
        "is_indexing": False,
        "status": "queued",
        "message": "无监督共性训练任务排队中...",
        "total_epochs": req.epochs,
    })
    _persist_ssl_state()
    _start_worker(background_ssl_training, req)
    return {"message": "无监督共性训练已启动。"}


@app.post("/api/ssl/train/stop")
def stop_ssl_training():
    if ssl_state["is_training"]:
        ssl_state["is_training"] = False
        ssl_state["message"] = "已发送安全停止信号；当前批次结束后保存断点。"
        _persist_ssl_state()
        return {"message": ssl_state["message"]}
    return {"message": "当前没有无监督编码器训练任务。"}


@app.post("/api/ssl/index/rebuild")
def rebuild_ssl_index(req: SSLIndexRequest):
    if not ssl_model_loaded or ssl_model is None or ssl_bundle is None:
        raise HTTPException(status_code=409, detail="请先训练无监督共性编码器。")
    if (
        ssl_state["is_running"]
        or training_state["is_training"]
        or appearance_state["is_training"]
        or maintenance_state["is_running"]
        or segmentation_state["is_running"]
    ):
        raise HTTPException(status_code=409, detail="已有训练或维护任务正在运行。")
    ssl_state.update({
        "is_running": True,
        "is_training": False,
        "is_indexing": True,
        "status": "queued",
        "message": "无监督图库索引刷新任务排队中...",
    })
    _persist_ssl_state()
    _start_worker(background_ssl_index, req)
    return {"message": "无监督图库索引刷新已启动。"}


@app.get("/api/ssl/status")
def get_ssl_status():
    indexed_count = len(ssl_index.get("records", [])) if ssl_index else 0
    current_count = int(get_database_overview().get("image_count", 0))
    metadata = {}
    if ssl_bundle:
        metadata = {
            "trained_at": ssl_bundle.get("trained_at"),
            "trained_epochs": ssl_bundle.get("trained_epochs", 0),
            "sample_count": ssl_bundle.get("sample_count", 0),
            "taxon_count": ssl_bundle.get("taxon_count", 0),
            "resolution": ssl_bundle.get("resolution", 224),
            "method": ssl_bundle.get("method"),
            "quality_summary": ssl_bundle.get("quality_summary", {}),
        }
    return {
        **ssl_state,
        "device": str(DEVICE),
        "model_loaded": bool(ssl_model_loaded),
        "index_loaded": ssl_index is not None,
        "index_stale": bool(ssl_index is not None and indexed_count != current_count),
        "indexed_count": indexed_count,
        "current_image_count": current_count,
        "observation_state_count": (
            int(ssl_index.get("observation_state_count", 0)) if ssl_index else 0
        ),
        "checkpoint_available": Path(SSL_CHECKPOINT_PATH).is_file(),
        "model_file": _model_file_info(SSL_MODEL_PATH),
        "checkpoint_file": _model_file_info(SSL_CHECKPOINT_PATH),
        "index_file": _model_file_info(SSL_INDEX_PATH),
        "metadata": metadata,
        "state_updated_at": (
            datetime.fromtimestamp(SSL_STATE_PATH.stat().st_mtime).isoformat(
                timespec="seconds"
            )
            if SSL_STATE_PATH.is_file() else None
        ),
    }


@app.get("/api/ssl/catalog")
def get_ssl_catalog():
    if not ssl_index:
        return []
    return ssl_index.get("catalog", [])


@app.get("/api/ssl/report/{tax_id}")
def get_ssl_report(tax_id: int, max_parts: int = 8):
    if ssl_state["is_running"]:
        raise HTTPException(status_code=503, detail="无监督训练或索引任务正在运行。")
    if not ssl_model_loaded or ssl_model is None:
        raise HTTPException(status_code=409, detail="请先训练无监督共性编码器。")
    if ssl_index is None:
        raise HTTPException(status_code=409, detail="请先建立无监督图库索引。")
    if not gpu_lock.acquire(blocking=False):
        raise HTTPException(status_code=503, detail="GPU 正在执行其他任务。")
    try:
        return create_ssl_report(
            ssl_model,
            ssl_index,
            tax_id,
            DEVICE,
            max_parts=min(max(int(max_parts), 3), 12),
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="无监督索引中不存在该类群。")
    finally:
        if ssl_model is not None:
            ssl_model.eval().cpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gpu_lock.release()


def _encode_png(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


@app.get("/api/appearance/generate/{tax_id}")
def generate_average_appearance(
        tax_id: int,
        variation_count: int = 3,
        variation_scale: float = 0.30,
):
    if appearance_state["is_training"]:
        raise HTTPException(status_code=409, detail="多模式生成器正在训练。")
    if not appearance_model_loaded or appearance_model is None or not appearance_bundle:
        raise HTTPException(status_code=409, detail="尚未训练多模式生成器。")
    variation_count = min(max(int(variation_count), 0), 6)
    variation_scale = min(max(float(variation_scale), 0.0), 1.0)
    if not gpu_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="GPU 正在执行其他任务。")
    try:
        try:
            catalog_row, mode_results = generate_appearances(
                appearance_model,
                appearance_bundle,
                tax_id,
                DEVICE,
                variation_count=variation_count,
                variation_scale=variation_scale,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="该类群不在当前多模式生成器中。") from exc
        return {
            "taxon": catalog_row,
            "modes": [
                {
                    key: value
                    for key, value in mode_result.items()
                    if key != "images"
                } | {
                    "center_png_base64": _encode_png(mode_result["images"][0]),
                    "variation_png_base64": [
                        _encode_png(image) for image in mode_result["images"][1:]
                    ],
                }
                for mode_result in mode_results
            ],
            "variation_scale": variation_scale,
            "scope": (
                "每张中心图对应当前深度表型模型发现的一个图库数据模式。"
                "它是合成的表型摘要，不是实际标本、模式标本或分类学诊断。"
            ),
        }
    finally:
        gpu_lock.release()


@app.get("/api/appearance/generate-species")
def generate_species_average_appearance(
        species: str,
        variation_count: int = 3,
        variation_scale: float = 0.30,
):
    if appearance_state["is_training"]:
        raise HTTPException(status_code=409, detail="多模式生成器正在训练。")
    if not appearance_model_loaded or appearance_model is None or not appearance_bundle:
        raise HTTPException(status_code=409, detail="尚未训练多模式生成器。")
    variation_count = min(max(int(variation_count), 0), 6)
    variation_scale = min(max(float(variation_scale), 0.0), 1.0)
    if not gpu_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="GPU 正在执行其他任务。")
    try:
        try:
            species_row, variants = generate_species_appearances(
                appearance_model,
                appearance_bundle,
                species,
                DEVICE,
                variation_count=variation_count,
                variation_scale=variation_scale,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="该物种不在当前多模式生成器中。") from exc
        return {
            "species": species_row,
            "variants": [
                {
                    "taxon": variant["taxon"],
                    "modes": [
                        {
                            key: value
                            for key, value in mode_result.items()
                            if key != "images"
                        } | {
                            "center_png_base64": _encode_png(
                                mode_result["images"][0]
                            ),
                            "variation_png_base64": [
                                _encode_png(image)
                                for image in mode_result["images"][1:]
                            ],
                        }
                        for mode_result in variant["modes"]
                    ],
                }
                for variant in variants
            ],
            "variation_scale": variation_scale,
            "scope": (
                "物种级接口保留每个变种及其模式，不再把不同变种平均成一张图。"
            ),
        }
    finally:
        gpu_lock.release()


def _model_file_info(path):
    file_path = Path(path)
    if not file_path.exists():
        return {"exists": False, "name": file_path.name}
    stat = file_path.stat()
    return {
        "exists": True,
        "name": file_path.name,
        "size_mb": round(stat.st_size / (1024 * 1024), 2),
        "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(
            timespec="seconds"
        ),
    }


@app.get("/api/overview")
def get_overview():
    """Expose a read-only health summary for the dashboard."""
    overview = get_database_overview()
    overview["model"] = {
        "device": str(DEVICE),
        "initialized": model is not None,
        "loaded": bool(model_weights_loaded),
        "base": _model_file_info(MODEL_PATH),
        "checkpoint": _model_file_info(CHKPT_BASE_PATH),
        "prototype_coverage": (
            round(overview["prototype_count"] / overview["taxonomy_count"] * 100, 1)
            if overview["taxonomy_count"] else 0.0
        ),
    }
    overview["training"] = dict(training_state)
    overview["appearance"] = {
        **dict(appearance_state),
        "model_loaded": bool(appearance_model_loaded),
        "model": _model_file_info(APPEARANCE_MODEL_PATH),
        "checkpoint": _model_file_info(APPEARANCE_CHECKPOINT_PATH),
        "taxon_count": (
            len(appearance_bundle.get("catalog", [])) if appearance_bundle else 0
        ),
    }
    overview["unsupervised_phenotype"] = {
        **dict(ssl_state),
        "model_loaded": bool(ssl_model_loaded),
        "index_loaded": ssl_index is not None,
        "indexed_count": len(ssl_index.get("records", [])) if ssl_index else 0,
        "observation_state_count": (
            int(ssl_index.get("observation_state_count", 0)) if ssl_index else 0
        ),
        "model": _model_file_info(SSL_MODEL_PATH),
        "checkpoint": _model_file_info(SSL_CHECKPOINT_PATH),
        "index": _model_file_info(SSL_INDEX_PATH),
    }
    overview["maintenance"] = dict(maintenance_state)
    overview["segmentation"] = {
        **dict(segmentation_state),
        "available": bool(HAS_SEGMENTATION_MODELS),
        "required_models": ["isnet-general-use.onnx", "u2net.onnx"],
    }
    overview["model_import"] = {
        "format": "Haworthia OMICS 模型包 ZIP + 整包 SHA-256",
        "max_size_mb": MAX_PACKAGE_BYTES // (1024 * 1024),
        "session_token": MODEL_IMPORT_TOKEN,
    }
    return overview


@app.post("/api/train/stop")
def stop_training():
    if training_state["is_training"]:
        training_state["is_training"] = False
        return {"message": "已发送停止信号，当前训练轮次结束后保存断点。"}
    return {"message": "无运行中的训练任务。"}


# ==========================================
# 替换路由 1: 开放集推理 (加入背景剥离与 Base64 回传)
# ==========================================
@app.post("/api/inference/predict")
async def predict_phenotype(
        file: UploadFile = File(...),
        rejection_threshold: float = Form(0.55),
        segmentation_mode: str = Form("adaptive"),
        segmentation_sensitivity: int = Form(70),
):
    if (
        training_state["is_training"]
        or appearance_state["is_training"]
        or ssl_state["is_running"]
        or segmentation_state["is_running"]
    ):
        raise HTTPException(status_code=503, detail="GPU正在执行后台任务，请稍后再试。")
    require_trained_model()
    require_segmentation_models()

    if segmentation_mode not in segmentation_engine.MODES:
        raise HTTPException(status_code=422, detail="未知分割模式。")
    segmentation_sensitivity = min(max(segmentation_sensitivity, 0), 100)

    image_bytes = await file.read()
    img = _open_rgb_with_exif(image_bytes)

    segmented = remove_background(img, segmentation_mode, segmentation_sensitivity)

    display_image = black_composite(segmented)
    buffered = io.BytesIO()
    display_image.save(buffered, format="JPEG")
    img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

    tensor_in, foreground_mask = val_transforms.apply_with_mask(segmented)
    tensor_in = tensor_in.unsqueeze(0).to(DEVICE)
    foreground_mask = foreground_mask.unsqueeze(0).to(DEVICE)

    with gpu_lock:
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                feat_vec = model(tensor_in, fg_mask=foreground_mask).float().cpu().numpy()[0]

    expected_bytes = EMBEDDING_DIM * 4
    rows = [r for r in get_all_cluster_prototypes() if r[4] and len(r[4]) == expected_bytes]
    if not rows:
        raise HTTPException(
            status_code=404,
            detail="数据库中尚无与当前双路模型匹配的类群原型，请先完成模型训练或重建多原型。",
        )

    proto_mat = np.stack([np.frombuffer(r[4], dtype=np.float32).copy() for r in rows])
    reranked = score_with_component_reranking(feat_vec, proto_mat)

    best_by_taxon = {}
    for idx_r, (tax_id, species, variant, cluster_index, _, _) in enumerate(rows):
        score_final = float(reranked["final_scores"][idx_r])
        previous = best_by_taxon.get(tax_id)
        if previous is None or score_final > previous["confidence"]:
            best_by_taxon[tax_id] = {
                "tax_id": int(tax_id),
                "label": f"{species} - {variant}",
                "confidence": score_final,
                "base_cosine": float(reranked["base_scores"][idx_r]),
                "gestalt_cosine": float(reranked["gestalt_scores"][idx_r]),
                "micro_cosine": float(reranked["micro_scores"][idx_r]),
                "outer_cosine": float(reranked["outer_scores"][idx_r]),
                "veto_penalty": float(reranked["veto_penalties"][idx_r]),
                "prototype": int(cluster_index) + 1,
            }

    sim_list = list(best_by_taxon.values())
    sim_list.sort(key=lambda x: x["confidence"], reverse=True)
    top_item = sim_list[0]
    top_similarity = top_item["confidence"]

    best_gestalt = max(sim_list, key=lambda x: x["gestalt_cosine"])
    best_micro = max(sim_list, key=lambda x: x["micro_cosine"])
    g_gap = best_gestalt["gestalt_cosine"] - top_item["gestalt_cosine"]
    m_gap = best_micro["micro_cosine"] - top_item["micro_cosine"]
    gm_spread = abs(top_item["gestalt_cosine"] - top_item["micro_cosine"])
    component_conflict = False
    component_conflict_note = ""
    if (best_gestalt["tax_id"] != top_item["tax_id"] and g_gap > 0.03) or (
        best_micro["tax_id"] != top_item["tax_id"] and m_gap > 0.03
    ):
        component_conflict = True
        component_conflict_note = (
            f"分项特征存在分化：整体株型最接近{best_gestalt['label']}，"
            f"叶缘与窗纹细节最接近{best_micro['label']}，建议结合栽培状态与叶尖细部人工复核。"
        )
    elif gm_spread > 0.14:
        component_conflict = True
        component_conflict_note = (
            f"分项得分落差较大（整体株型{top_item['gestalt_cosine']:.3f}，"
            f"叶缘与窗纹{top_item['micro_cosine']:.3f}），可能受徒长、控水包拢或局部遮挡影响。"
        )

    return {
        "predictions": sim_list[:5],
        "segmented_image_base64": img_b64,
        "is_unknown": bool(top_similarity < rejection_threshold),
        "top_similarity": float(top_similarity),
        "rejection_threshold": float(rejection_threshold),
        "component_conflict": bool(component_conflict),
        "component_conflict_note": component_conflict_note,
    }


# ==========================================
# 扩展路由 1: 数据流导入与物理回溯删除
# ==========================================
@app.post("/api/taxonomy/upload")
async def upload_image(
        species: str = Form(...),
        variant: str = Form(...),
        segmentation_mode: str = Form("adaptive"),
        segmentation_sensitivity: int = Form(70),
        file: UploadFile = File(...)
):
    if (
        training_state["is_training"]
        or appearance_state["is_training"]
        or ssl_state["is_running"]
        or segmentation_state["is_running"]
    ):
        raise HTTPException(status_code=409, detail="训练或重分割任务正在运行。")
    require_segmentation_models()
    if segmentation_mode not in segmentation_engine.MODES:
        raise HTTPException(status_code=422, detail="未知分割模式。")
    segmentation_sensitivity = min(max(segmentation_sensitivity, 0), 100)
    tax_id, is_new = insert_taxonomy(species, variant)

    image_bytes = await file.read()
    img = _open_rgb_with_exif(image_bytes)
    img.thumbnail((768, 768))

    image_token = uuid.uuid4().hex[:12]
    op = os.path.join(IMG_DIR, f"{tax_id}_{image_token}_orig.jpg")
    sp = os.path.join(IMG_DIR, f"{tax_id}_{image_token}_seg.png")
    img.save(op)

    segmented, metrics = remove_background(
        img, segmentation_mode, segmentation_sensitivity, return_metrics=True
    )
    segmented.save(sp)

    insert_image_record(tax_id, op, sp)
    _record_operation(
        "import_images",
        tax_id=tax_id,
        species=species,
        variant=variant,
        item_count=1,
        details=f"分割模式：{segmentation_mode}，灵敏度：{segmentation_sensitivity}",
        merge_window_seconds=300,
    )
    return {
        "message": "入库成功",
        "tax_id": tax_id,
        "is_new_taxon": is_new,
        "segmentation": metrics,
    }


@app.post("/api/taxonomy/segment-preview")
async def preview_segmentation(
        file: UploadFile = File(...),
        segmentation_mode: str = Form("adaptive"),
        segmentation_sensitivity: int = Form(70),
):
    if (
        training_state["is_training"]
        or appearance_state["is_training"]
        or ssl_state["is_running"]
        or segmentation_state["is_running"]
    ):
        raise HTTPException(status_code=409, detail="训练或重分割任务正在运行。")
    require_segmentation_models()
    if segmentation_mode not in segmentation_engine.MODES:
        raise HTTPException(status_code=422, detail="未知分割模式。")

    image_bytes = await file.read()
    image = _open_rgb_with_exif(image_bytes)
    image.thumbnail((768, 768))
    segmented, metrics = remove_background(
        image,
        segmentation_mode,
        min(max(segmentation_sensitivity, 0), 100),
        return_metrics=True,
    )

    buffer = io.BytesIO()
    checker_composite(segmented).save(buffer, format="JPEG", quality=92)
    return {
        "preview_base64": base64.b64encode(buffer.getvalue()).decode("utf-8"),
        "metrics": metrics,
    }


@app.get("/api/taxonomy/records")
def list_records():
    return [
        {
            "id": row[0],
            "species": row[1],
            "variant": row[2],
            "image_count": row[3],
            "has_prototype": bool(row[4]),
        }
        for row in get_taxonomy_records_with_counts()
    ]


@app.get("/api/taxonomy/operations/recent")
def list_recent_operations(limit: int = 20):
    action_labels = {
        "import_images": "导入图片",
        "resegment_image": "单图重分割",
        "delete_image": "删除图片",
        "delete_taxon": "删除类群",
        "bulk_resegment": "批量重分割",
        "restore_segments": "恢复分割备份",
    }
    return [
        {
            "id": row[0],
            "created_at": row[1],
            "action": row[2],
            "action_label": action_labels.get(row[2], row[2]),
            "tax_id": row[3],
            "species": row[4],
            "variant": row[5],
            "image_id": row[6],
            "item_count": row[7],
            "details": row[8],
        }
        for row in get_recent_operations(limit)
    ]


@app.get("/api/taxonomy/{tax_id}/images")
def list_taxonomy_images(
        tax_id: int,
        sensitivity: int = 70,
        page: int = 1,
        page_size: int = 8,
):
    sensitivity = min(max(sensitivity, 0), 100)
    records, total, page, total_pages = get_image_records_page(
        tax_id, page, page_size
    )
    results = []
    for image_id, record_tax_id, orig_path, seg_path in records:
        if not os.path.exists(orig_path) or not os.path.exists(seg_path):
            continue
        original_mtime = Path(orig_path).stat().st_mtime_ns
        segment_mtime = Path(seg_path).stat().st_mtime_ns
        segmented_preview, metrics = _cached_segment_preview(
            seg_path, segment_mtime, sensitivity
        )
        results.append({
            "id": image_id,
            "tax_id": record_tax_id,
            "original_preview_base64": _cached_original_preview(
                orig_path, original_mtime
            ),
            "segmented_preview_base64": segmented_preview,
            "metrics": metrics,
        })
    return {
        "items": results,
        "total": total,
        "page": page,
        "page_size": min(max(page_size, 1), 48),
        "total_pages": total_pages,
    }


@app.post("/api/taxonomy/images/{image_id}/resegment")
def resegment_single_image(image_id: int, req: IndividualResegmentRequest):
    if (
        training_state["is_training"]
        or appearance_state["is_training"]
        or ssl_state["is_running"]
        or maintenance_state["is_running"]
        or segmentation_state["is_running"]
    ):
        raise HTTPException(status_code=409, detail="已有训练或维护任务正在运行。")
    require_segmentation_models()
    record = get_image_record(image_id)
    if record is None:
        raise HTTPException(status_code=404, detail="图像记录不存在。")
    _, tax_id, orig_path, seg_path = record
    if not os.path.exists(orig_path) or not os.path.exists(seg_path):
        raise HTTPException(status_code=404, detail="原图或分割图文件缺失。")
    if not gpu_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="计算资源已被锁定。")

    temporary_path = Path(seg_path).with_suffix(".single.new.png")
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        backup_dir = Path("backups") / "individual_segments"
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup_path = backup_dir / f"{timestamp}_{image_id}_{Path(seg_path).name}"
        shutil.copy2(seg_path, backup_path)

        image = _open_rgb_with_exif(orig_path)
        segmented, metrics = remove_background(
            image, req.mode, req.sensitivity, return_metrics=True
        )
        segmented.save(temporary_path, format="PNG")
        os.replace(temporary_path, seg_path)
        _clear_preview_cache()
        taxonomy = next(
            (row for row in get_taxonomy_records() if row[0] == tax_id),
            (tax_id, "", ""),
        )
        _record_operation(
            "resegment_image",
            tax_id=tax_id,
            species=taxonomy[1],
            variant=taxonomy[2],
            image_id=image_id,
            details=f"模式：{req.mode}，灵敏度：{req.sensitivity}",
        )
        return {
            "message": "单图重分割完成。",
            "image_id": image_id,
            "tax_id": tax_id,
            "backup_path": str(backup_path.resolve()),
            "segmented_preview_base64": encode_preview(segmented, checker=True),
            "metrics": metrics,
        }
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
        gpu_lock.release()


@app.delete("/api/taxonomy/images/{image_id}")
def delete_single_image(image_id: int):
    if (
        training_state["is_training"]
        or appearance_state["is_training"]
        or ssl_state["is_running"]
        or maintenance_state["is_running"]
        or segmentation_state["is_running"]
    ):
        raise HTTPException(status_code=409, detail="已有训练或维护任务正在运行。")
    record = get_image_record(image_id)
    if record is None:
        raise HTTPException(status_code=404, detail="图像记录不存在。")
    _, tax_id, orig_path, seg_path = record

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    archive_dir = Path("backups") / "deleted_images" / f"{timestamp}_{image_id}"
    archive_dir.mkdir(parents=True, exist_ok=False)
    for path in (orig_path, seg_path):
        if os.path.exists(path):
            shutil.copy2(path, archive_dir / Path(path).name)

    if not delete_image_record(image_id):
        raise HTTPException(status_code=500, detail="数据库图像记录删除失败。")
    for path in (orig_path, seg_path):
        if os.path.exists(path):
            os.remove(path)
    _clear_preview_cache()
    taxonomy = next(
        (row for row in get_taxonomy_records() if row[0] == tax_id),
        (tax_id, "", ""),
    )
    _record_operation(
        "delete_image",
        tax_id=tax_id,
        species=taxonomy[1],
        variant=taxonomy[2],
        image_id=image_id,
        details="原图与分割图已归档",
    )
    return {
        "message": "图像已从数据集删除并归档。",
        "remaining": get_image_count_by_tax(tax_id),
        "archive_path": str(archive_dir.resolve()),
    }


@app.delete("/api/taxonomy/delete/{tax_id}")
def delete_record(tax_id: int):
    if (
        training_state["is_training"]
        or appearance_state["is_training"]
        or ssl_state["is_running"]
        or segmentation_state["is_running"]
    ):
        raise HTTPException(status_code=503, detail="计算引擎训练中，禁止回溯数据库。")
    deleted = delete_taxonomy_cascade(tax_id)
    _clear_preview_cache()
    if deleted["deleted"]:
        _record_operation(
            "delete_taxon",
            tax_id=tax_id,
            species=deleted["species"],
            variant=deleted["variant"],
            item_count=max(deleted["image_count"], 1),
            details=f"同时删除 {deleted['image_count']} 张图片",
        )
    return {"message": f"成功回溯清除类群节点 (ID: {tax_id}) 及其物理影像"}


_dendrogram_cache_lock = threading.Lock()
DENDROGRAM_MACRO_CACHE_PATH = RUNTIME_DIR / "backbone_macro_prototypes.npz"
_DENDROGRAM_CLADE_PALETTE = [
    "#2b5c8f",
    "#3d7a5a",
    "#8c564b",
    "#6a51a3",
    "#9e6b24",
    "#297873",
    "#944663",
    "#556b2f",
]


def _format_dendrogram_taxon_labels(rows) -> list[str]:
    species_var_counts: dict[str, int] = defaultdict(int)
    for r in rows:
        sp_key = r[1].replace("Haworthia", "").strip().lower()
        species_var_counts[sp_key] += 1

    labels = []
    for r in rows:
        sp = r[1].replace("Haworthia", "").strip()
        var = (r[2] or "").strip()
        if not var or var.lower() == "default":
            labels.append(f"H. {sp}")
        elif var.lower() == sp.lower() and species_var_counts[sp.lower()] <= 1:
            labels.append(f"H. {sp}")
        else:
            labels.append(f"H. {sp} var. {var}")
    return labels


def _load_macro_pair(item):
    tax_id, orig_path, seg_path = item
    target_path = seg_path if (seg_path and os.path.exists(seg_path)) else orig_path
    if not target_path or not os.path.exists(target_path):
        return None
    try:
        with Image.open(target_path) as raw_img:
            img = ImageOps.exif_transpose(raw_img).convert("RGBA")
        img_tensor, mask_tensor = val_transforms.apply_with_mask(img)
        return int(tax_id), img_tensor, mask_tensor
    except Exception:
        return None


def _get_backbone_macro_prototypes(rows) -> np.ndarray:
    require_trained_model()
    conn = sqlite3.connect(DB_PATH)
    try:
        img_rows = conn.execute(
            "SELECT tax_id, orig_path, seg_path FROM images ORDER BY id"
        ).fetchall()
    finally:
        conn.close()

    if not img_rows:
        raise HTTPException(status_code=400, detail="图库中没有可用于提取主干宏观特征的图像。")

    model_stat = os.stat(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
    tax_ids_ordered = [int(r[0]) for r in rows]
    cache_sig = (
        f"v1_dino_b11_micro49|"
        f"{model_stat.st_mtime_ns if model_stat else 0}|"
        f"{model_stat.st_size if model_stat else 0}|"
        f"{len(img_rows)}|"
        f"{','.join(str(tid) for tid in tax_ids_ordered)}"
    )

    with _dendrogram_cache_lock:
        if DENDROGRAM_MACRO_CACHE_PATH.is_file():
            try:
                with np.load(DENDROGRAM_MACRO_CACHE_PATH, allow_pickle=False) as cached:
                    saved_sig = str(cached["sig"].item()) if "sig" in cached else ""
                    if saved_sig == cache_sig:
                        saved_ids = cached["tax_ids"].astype(np.int64).tolist()
                        saved_vecs = cached["vectors"].astype(np.float32)
                        vec_map = {tid: saved_vecs[idx] for idx, tid in enumerate(saved_ids)}
                        if all(tid in vec_map for tid in tax_ids_ordered):
                            return np.stack([vec_map[tid] for tid in tax_ids_ordered], axis=0)
            except Exception:
                pass

    if training_state.get("is_training"):
        raise HTTPException(
            status_code=409,
            detail="模型正在训练中，请待训练完成后再提取主干宏观特征树，或先切换其余两种度量空间查看。",
        )

    sums_by_tax: dict[int, np.ndarray] = {}
    counts_by_tax: dict[int, int] = defaultdict(int)
    batch_size = 48
    use_amp = DEVICE.type == "cuda"

    with gpu_lock:
        model.eval()
        with ThreadPoolExecutor(max_workers=4) as pool, torch.no_grad():
            for start in range(0, len(img_rows), batch_size):
                chunk = img_rows[start : start + batch_size]
                loaded = [item for item in pool.map(_load_macro_pair, chunk) if item is not None]
                if not loaded:
                    continue
                b_tids = [item[0] for item in loaded]
                b_imgs = torch.stack([item[1] for item in loaded], dim=0).to(DEVICE, non_blocking=True)
                b_masks = torch.stack([item[2] for item in loaded], dim=0).to(DEVICE, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    vecs = model.extract_backbone_macro_vector(b_imgs, fg_mask=b_masks)
                vecs_np = vecs.float().cpu().numpy()
                for tid, vec in zip(b_tids, vecs_np):
                    if tid not in sums_by_tax:
                        sums_by_tax[tid] = vec.astype(np.float64, copy=True)
                    else:
                        sums_by_tax[tid] += vec.astype(np.float64)
                    counts_by_tax[tid] += 1

    if not sums_by_tax:
        raise HTTPException(status_code=400, detail="未能读取有效分割图像以构建主干宏观特征树。")

    feat_dim = next(iter(sums_by_tax.values())).shape[0]
    global_mean = np.mean(np.stack(list(sums_by_tax.values()), axis=0), axis=0)
    global_mean = global_mean / max(float(np.linalg.norm(global_mean)), 1e-8)

    ordered_vecs = []
    for tid in tax_ids_ordered:
        if tid in sums_by_tax and counts_by_tax[tid] > 0:
            v = sums_by_tax[tid] / float(counts_by_tax[tid])
            norm = float(np.linalg.norm(v))
            v = (v / norm) if norm > 1e-8 else global_mean
        else:
            v = np.zeros(feat_dim, dtype=np.float64) + global_mean
        ordered_vecs.append(v.astype(np.float32))
    result_matrix = np.stack(ordered_vecs, axis=0)

    with _dendrogram_cache_lock:
        try:
            DENDROGRAM_MACRO_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = DENDROGRAM_MACRO_CACHE_PATH.with_name(
                f"backbone_macro_{os.getpid()}_{uuid.uuid4().hex}.tmp.npz"
            )
            np.savez(
                tmp_path,
                sig=np.array(cache_sig),
                tax_ids=np.asarray(tax_ids_ordered, dtype=np.int64),
                vectors=result_matrix,
            )
            os.replace(tmp_path, DENDROGRAM_MACRO_CACHE_PATH)
        except OSError:
            pass

    return result_matrix


def _compute_geodesic_distance_matrix(feats: np.ndarray, k_neighbors: int = 6) -> np.ndarray:
    sim = np.clip(np.dot(feats, feats.T), -1.0, 1.0).astype(np.float64)
    # 单位超球面上的内蕴黎曼弧长（归一化到[0, 1]），严格满足三角不等式，避免(1-cos)平方项破坏测地累加可加性
    base_dist = np.arccos(sim) / np.pi
    np.fill_diagonal(base_dist, 0.0)
    n = len(base_dist)
    k = min(max(2, int(k_neighbors)), n - 1)

    adj = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        nbrs = np.argsort(base_dist[i])[1 : k + 1]
        for j in nbrs:
            w = max(float(base_dist[i, j]), 1e-6)
            if adj[i, j] == 0.0 or w < adj[i, j]:
                adj[i, j] = w
                adj[j, i] = w

    mst_input = base_dist.copy()
    mst_input[mst_input <= 0.0] = 1e-6
    np.fill_diagonal(mst_input, 0.0)
    mst = minimum_spanning_tree(mst_input).toarray()
    mst_edges = np.argwhere(mst > 0.0)
    for u, v in mst_edges:
        w = max(float(base_dist[u, v]), 1e-6)
        if adj[u, v] == 0.0 or w < adj[u, v]:
            adj[u, v] = w
            adj[v, u] = w

    geo = shortest_path(adj, method="D", directed=False, unweighted=False)
    geo = 0.5 * (geo + geo.T)
    np.fill_diagonal(geo, 0.0)
    return geo


@app.get("/api/evolution/dendrogram")
def plot_dendrogram(metric: Literal["backbone", "geodesic", "projector"] = "backbone"):
    rows = [r for r in get_all_prototypes() if r[3] and len(r[3]) == EMBEDDING_DIM * 4]
    if len(rows) <= 2:
        raise HTTPException(status_code=400, detail="已构建原型的类群不足3个，暂无法绘制层次聚类树。")

    labels = _format_dendrogram_taxon_labels(rows)
    proj_feats = np.stack([np.frombuffer(r[3], dtype=np.float32) for r in rows], axis=0)
    proj_norms = np.linalg.norm(proj_feats, axis=1, keepdims=True).clip(min=1e-8)
    proj_feats = proj_feats / proj_norms

    if metric == "backbone":
        macro_feats = _get_backbone_macro_prototypes(rows)
        sim_matrix = np.clip(np.dot(macro_feats, macro_feats.T), -1.0, 1.0)
        dist_matrix = np.clip(1.0 - sim_matrix, 0.0, 2.0).astype(np.float64)
        np.fill_diagonal(dist_matrix, 0.0)
        xlabel = "主干宏观特征余弦距离（1 - cos）"
    elif metric == "geodesic":
        dist_matrix = _compute_geodesic_distance_matrix(proj_feats, k_neighbors=6)
        xlabel = "流形局部近邻测地距离（k=6最短过渡链）"
    else:
        sim_matrix = np.clip(np.dot(proj_feats, proj_feats.T), -1.0, 1.0)
        dist_matrix = np.clip(1.0 - sim_matrix, 0.0, 2.0).astype(np.float64)
        np.fill_diagonal(dist_matrix, 0.0)
        xlabel = "192维判别投影余弦距离（1 - cos）"

    dist_array = dist_matrix[np.triu_indices(len(dist_matrix), k=1)]
    Z = linkage(dist_array, method="average", optimal_ordering=True)
    max_height = float(np.max(Z[:, 2])) if len(Z) else 1.0
    color_threshold = 0.60 * max_height

    fig_height = max(5.0, len(labels) * 0.24)
    fig, ax = plt.subplots(figsize=(10.2, fig_height))
    set_link_color_palette(_DENDROGRAM_CLADE_PALETTE)
    try:
        dendrogram(
            Z,
            labels=labels,
            ax=ax,
            orientation="right",
            leaf_font_size=8.8,
            color_threshold=color_threshold,
            above_threshold_color="#7f8c8d",
        )
    finally:
        set_link_color_palette(None)

    ax.set_xlabel(xlabel, fontsize=9.5, color="#334155", labelpad=8)
    ax.tick_params(axis="x", labelsize=8.5, colors="#475569")
    ax.tick_params(axis="y", labelsize=8.8, colors="#1e293b")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.margins(y=0.006)











    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.grid(axis='x', linestyle='--', alpha=0.4)

    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=150)
    plt.close(fig)
    buf.seek(0)
    return Response(
        content=buf.getvalue(),
        media_type="image/png",
        headers={"X-Dendrogram-Metric": metric},
    )


def _visual_evidence_metrics(orig_path, seg_path, sensitivity=70):
    """Compute image-derived evidence without assigning botanical meaning."""
    with Image.open(seg_path) as segmented:
        if "A" in segmented.getbands():
            alpha_image = segmented.getchannel("A").copy()
        else:
            alpha_image = Image.new("L", segmented.size, 255)
    metrics = segmentation_engine.analyze_alpha(alpha_image, sensitivity)
    alpha = np.asarray(alpha_image, dtype=np.float32) / 255.0
    foreground = alpha > 0.10
    height, width = alpha.shape
    if foreground.any():
        ys, xs = np.where(foreground)
        bbox_width = int(xs.max() - xs.min() + 1)
        bbox_height = int(ys.max() - ys.min() + 1)
        bbox_area_ratio = float(bbox_width * bbox_height / alpha.size)
        bbox_aspect_ratio = float(bbox_width / max(bbox_height, 1))
        weighted = np.clip(alpha, 0.0, 1.0)
        total_weight = float(weighted.sum())
        center_x = float((weighted * np.arange(width)[None, :]).sum() / max(total_weight, 1e-6) / width)
        center_y = float((weighted * np.arange(height)[:, None]).sum() / max(total_weight, 1e-6) / height)
        center_offset = float(np.hypot(center_x - 0.5, center_y - 0.5))
    else:
        bbox_area_ratio = 0.0
        bbox_aspect_ratio = 0.0
        center_offset = 1.0

    with Image.open(orig_path) as original:
        rgb = np.asarray(ImageOps.exif_transpose(original).convert("RGB"), dtype=np.float32) / 255.0
    if rgb.shape[:2] != alpha.shape:
        rgb_image = Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB")
        rgb = np.asarray(rgb_image.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    pixels = rgb[alpha > 0.50]
    if pixels.size:
        brightness = float(pixels.mean())
        saturation = float((pixels.max(axis=1) - pixels.min(axis=1)).mean())
    else:
        brightness = 0.0
        saturation = 0.0
    metrics.update({
        "bbox_area_ratio": bbox_area_ratio,
        "bbox_aspect_ratio": bbox_aspect_ratio,
        "center_offset": center_offset,
        "masked_brightness": brightness,
        "masked_saturation": saturation,
    })
    metrics.update(measure_display_metrics(orig_path, seg_path))
    return metrics


def _preview_pair(orig_path, seg_path, sensitivity=70):
    original_preview = _cached_original_preview(
        orig_path, os.stat(orig_path).st_mtime_ns
    )
    segmented_preview, _ = _cached_segment_preview(
        seg_path, os.stat(seg_path).st_mtime_ns, sensitivity
    )
    return original_preview, segmented_preview


def _extract_record_features(records):
    """Extract current-model embeddings for a small, user-selected taxon."""
    tensors = []
    masks = []
    for _, _, orig_path, seg_path in records:
        with Image.open(orig_path) as original, Image.open(seg_path) as segmented:
            if "A" in segmented.getbands():
                alpha = segmented.getchannel("A").copy()
            else:
                alpha = Image.new("L", segmented.size, 255)
            tensor, mask = val_transforms.apply_with_mask(
                ImageOps.exif_transpose(original).convert("RGB"), alpha
            )
        tensors.append(tensor)
        masks.append(mask)

    if not tensors:
        return torch.empty((0, EMBEDDING_DIM))
    images = torch.stack(tensors).to(DEVICE)
    foreground = torch.stack(masks).to(DEVICE)
    model.eval()
    with torch.no_grad():
        features = model(images, fg_mask=foreground).cpu()
    return features


def _typical_feature_cache_key(tax_id, records):
    model_path = Path(MODEL_PATH)
    model_signature = (
        model_path.stat().st_mtime_ns,
        model_path.stat().st_size,
    ) if model_path.exists() else (0, 0)
    image_signature = tuple(
        (
            int(image_id),
            str(orig_path),
            os.stat(orig_path).st_mtime_ns,
            os.stat(orig_path).st_size,
            str(seg_path),
            os.stat(seg_path).st_mtime_ns,
            os.stat(seg_path).st_size,
        )
        for image_id, _, orig_path, seg_path in records
    )
    return int(tax_id), model_signature, image_signature


def _cached_record_features(tax_id, records):
    key = _typical_feature_cache_key(tax_id, records)
    with typical_feature_cache_lock:
        cached = typical_feature_cache.get(key)
        if cached is not None:
            typical_feature_cache.move_to_end(key)
            return cached, True

    features = _extract_record_features(records)
    with typical_feature_cache_lock:
        typical_feature_cache[key] = features
        typical_feature_cache.move_to_end(key)
        while len(typical_feature_cache) > TYPICAL_FEATURE_CACHE_LIMIT:
            typical_feature_cache.popitem(last=False)
    return features, False


def _build_appearance_mode_manifest(state_bus=None, progress_callback=None):
    """Build deterministic image-to-mode assignments from the phenotype model."""
    require_trained_model()
    taxonomy_rows = get_taxonomy_records()
    usable_taxa = []
    for tax_id, species, variant in taxonomy_rows:
        records = [
            row for row in get_image_records_by_tax(tax_id)
            if os.path.exists(row[2]) and os.path.exists(row[3])
        ]
        if records:
            usable_taxa.append((tax_id, species, variant, records))
    if not usable_taxa:
        raise ValueError("图库中没有可用于多模式生成器的图片。")

    manifest = {
        "phenotype_dim": EMBEDDING_DIM,
        "source": "current_metric_model_taxon_modes",
        "modes": [],
        "image_modes": {},
    }
    mode_index = 0
    for taxon_index, (tax_id, species, variant, records) in enumerate(
        usable_taxa, 1
    ):
        if state_bus is not None:
            state_bus.update({
                "message": (
                    "正在提取表型并发现变种模式："
                    f"{taxon_index} / {len(usable_taxa)} · "
                    f"{species} {variant}"
                ),
                "mode_preparation_current": taxon_index,
                "mode_preparation_total": len(usable_taxa),
            })
        if progress_callback is not None:
            progress_callback()
        features, _ = _cached_record_features(tax_id, records)
        normalized = F.normalize(features, p=2, dim=1).numpy()
        discovery = discover_typical_modes(normalized)
        for mode in discovery["modes"]:
            member_indices = mode["member_indices"]
            member_features = normalized[member_indices]
            center = member_features.mean(axis=0)
            center /= max(float(np.linalg.norm(center)), 1e-8)
            manifest["modes"].append({
                "mode_index": mode_index,
                "tax_id": int(tax_id),
                "mode": int(mode["mode"]),
                "sample_count": int(mode["assigned_image_count"]),
                "support_fraction": float(mode["support_fraction"]),
                "cohesion_mean": float(mode["cohesion_mean"]),
                "phenotype_center": center.astype(float).tolist(),
            })
            for member_index in member_indices:
                image_id = int(records[int(member_index)][0])
                manifest["image_modes"][str(image_id)] = mode_index
            mode_index += 1
    if state_bus is not None:
        state_bus["mode_count"] = len(manifest["modes"])
    if progress_callback is not None:
        progress_callback()
    return manifest


def _taxon_lookup():
    return {
        row[0]: {
            "id": row[0],
            "species": row[1],
            "variant": row[2],
        }
        for row in get_taxonomy_records()
    }


@app.get("/api/typical-appearance/{tax_id}")
@app.get("/api/evidence/report/{tax_id}")
def typical_appearance_report(tax_id: int, sensitivity: int = 70):
    """Discover deep embedding modes and return real representative images."""
    if (
        training_state["is_training"]
        or appearance_state["is_training"]
        or ssl_state["is_running"]
        or segmentation_state["is_running"]
    ):
        raise HTTPException(status_code=503, detail="训练或重分割正在占用计算资源。")
    require_trained_model()
    taxon = _taxon_lookup().get(tax_id)
    if taxon is None:
        raise HTTPException(status_code=404, detail="类群记录不存在。")
    records = get_image_records_by_tax(tax_id)
    records = [r for r in records if os.path.exists(r[2]) and os.path.exists(r[3])]
    if not records:
        raise HTTPException(status_code=404, detail="该类群没有可用图像。")

    sensitivity = min(max(int(sensitivity), 0), 100)
    visual_rows = []
    for image_id, _, orig_path, seg_path in records:
        metrics = _visual_evidence_metrics(orig_path, seg_path, sensitivity)
        visual_rows.append({
            "image_id": image_id,
            "orig_path": orig_path,
            "seg_path": seg_path,
            "metrics": metrics,
        })
    scored_metrics = score_display_suitability(
        [row["metrics"] for row in visual_rows]
    )
    for row, metrics in zip(visual_rows, scored_metrics):
        row["metrics"] = metrics

    if not gpu_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="GPU 正在执行其他任务。")
    try:
        features, feature_cache_hit = _cached_record_features(tax_id, records)
    finally:
        gpu_lock.release()

    discovery = discover_typical_modes(
        F.normalize(features, p=2, dim=1).numpy(),
        [row["metrics"].get("quality_score", 0.0) for row in visual_rows],
        [
            row["metrics"].get("display_suitability_score", 0.0)
            for row in visual_rows
        ],
        [
            row["metrics"].get("display_candidate_eligible", False)
            for row in visual_rows
        ],
    )

    mode_by_member = {}
    for mode in discovery["modes"]:
        for member_index, similarity in zip(
            mode["member_indices"], mode["member_similarities"]
        ):
            mode_by_member[member_index] = (mode["mode"], similarity)
    for index, row in enumerate(visual_rows):
        row["best_prototype"], row["model_similarity"] = mode_by_member[index]

    numeric_keys = [
        "foreground_ratio", "bbox_area_ratio", "bbox_aspect_ratio", "center_offset",
        "masked_brightness", "masked_saturation", "quality_score", "translucent_fraction",
        "display_suitability_score", "sharpness_score",
    ]
    aggregate = {
        key: {
            "median": float(np.median([row["metrics"][key] for row in visual_rows])),
            "p10": float(np.percentile([row["metrics"][key] for row in visual_rows], 10)),
            "p90": float(np.percentile([row["metrics"][key] for row in visual_rows], 90)),
        }
        for key in numeric_keys
    }
    suspicious_count = sum(row["metrics"].get("suspicious", False) for row in visual_rows)
    observations = [
        {
            "label": "主体覆盖",
            "text": f"前景占图像面积中位数 {aggregate['foreground_ratio']['median'] * 100:.1f}%，样本范围覆盖第10至第90百分位。",
            "basis": "分割掩膜",
        },
        {
            "label": "轮廓框比例",
            "text": f"前景外接框面积占比中位数 {aggregate['bbox_area_ratio']['median'] * 100:.1f}%，长宽比中位数 {aggregate['bbox_aspect_ratio']['median']:.2f}。",
            "basis": "分割轮廓",
        },
        {
            "label": "主体位置",
            "text": f"前景重心距画面中心中位数 {aggregate['center_offset']['median']:.3f}；数值越小表示主体越居中。",
            "basis": "Alpha 加权重心",
        },
        {
            "label": "颜色统计",
            "text": f"前景亮度中位数 {aggregate['masked_brightness']['median']:.3f}，颜色离散度代理值 {aggregate['masked_saturation']['median']:.3f}。",
            "basis": "原图前景区域",
        },
        {
            "label": "分割可靠性",
            "text": f"{suspicious_count} / {len(visual_rows)} 张图像仍被自动质量指标标记为疑似问题。",
            "basis": "分割质量指标",
        },
    ]

    board = []
    evidence_images = []
    for mode in discovery["modes"]:
        source = visual_rows[mode["representative_index"]]
        original_preview, segmented_preview = _preview_pair(
            source["orig_path"], source["seg_path"], sensitivity
        )
        standardized_preview = encode_preview(
            standardized_specimen_image(source["orig_path"], source["seg_path"]),
            size=280,
        )
        silhouette_preview, silhouette_stats = silhouette_probability_image(
            [visual_rows[index]["seg_path"] for index in mode["member_indices"]],
            size=280,
        )
        mode_member_rows = [
            {**visual_rows[m_idx], "similarity": float(m_sim)}
            for m_idx, m_sim in zip(mode["member_indices"], mode["member_similarities"])
        ]
        rep_local_idx = (
            mode["member_indices"].index(mode["representative_index"])
            if mode["representative_index"] in mode["member_indices"]
            else 0
        )
        syn_result = synthesize_mode_typical_appearance(
            mode_member_rows,
            representative_local_index=rep_local_idx,
            size=300,
        )
        support_images = []
        for support_index in mode.get("support_indices", []):
            support = visual_rows[support_index]
            support_images.append({
                "image_id": support["image_id"],
                "similarity": support["model_similarity"],
                "display_suitability_score": support["metrics"].get(
                    "display_suitability_score", 0.0
                ),
                "standardized_preview_base64": encode_preview(
                    standardized_specimen_image(
                        support["orig_path"], support["seg_path"]
                    ),
                    size=220,
                ),
            })
        board.append({
            "prototype": mode["mode"],
            "assigned_image_count": mode["assigned_image_count"],
            "support_fraction": mode["support_fraction"],
            "cohesion_mean": mode["cohesion_mean"],
            "cohesion_p10": mode["cohesion_p10"],
            "dispersion": mode["dispersion"],
            "quality_score": mode["quality_score"],
            "similarity": mode["representative_similarity"],
            "representative_score": mode.get("representative_score", 0.0),
            "display_suitability_score": mode.get(
                "representative_display_score", 0.0
            ),
            "display_candidate_eligible": mode.get(
                "representative_eligible", False
            ),
            "eligible_image_count": mode.get("eligible_image_count", 0),
            "display_flags": source["metrics"].get("display_flags", []),
            "image_id": source["image_id"],
            "original_preview_base64": original_preview,
            "segmented_preview_base64": segmented_preview,
            "standardized_preview_base64": standardized_preview,
            "synthesized_preview_base64": _encode_png(syn_result["synthesized_preview"]),
            "synthesized_rgba_png_base64": _encode_png(syn_result["synthesized_rgba"]),
            "sdf_contour_preview_base64": _encode_png(syn_result["sdf_contour_image"]),
            "naive_average_preview_base64": _encode_png(syn_result["naive_average_preview"]),
            "synthesis_stats": syn_result["synthesis_stats"],
            "silhouette_preview_base64": encode_preview(
                silhouette_preview, size=280
            ),
            "silhouette_stats": silhouette_stats,
            "support_images": support_images,
            "status": "standardized_multimodal_atlas",
        })
        for evidence_index in mode["evidence_indices"]:
            evidence = visual_rows[evidence_index]
            evidence_original, evidence_segmented = _preview_pair(
                evidence["orig_path"], evidence["seg_path"], sensitivity
            )
            evidence_images.append({
                "image_id": evidence["image_id"],
                "best_prototype": mode["mode"],
                "similarity": evidence["model_similarity"],
                "metrics": evidence["metrics"],
                "original_preview_base64": evidence_original,
                "segmented_preview_base64": evidence_segmented,
                "standardized_preview_base64": encode_preview(
                    standardized_specimen_image(
                        evidence["orig_path"], evidence["seg_path"]
                    ),
                    size=220,
                ),
            })

    return {
        "taxon": taxon,
        "image_count": len(visual_rows),
        "method": "standardized_multimodal_phenotype_atlas",
        "atlas_scope": (
            "图谱先按深度表型发现 1–3 个数据模式，再在每个模式内按完整度、"
            "居中程度、清晰度与分割可靠性筛选真实代表图。平均轮廓表示图库中的"
            "前景出现概率，不是生成植物，也不是分类学模式标本。"
        ),
        "interpretation_scope": (
            "每个模式先提取群体有符号距离场中值轮廓与CIELAB共识肌色，再经多尺度相位锁定拉普拉斯金字塔合成典型样貌，"
            "并并列展示真实代表株以供核查；合成图用于概括当前图库表型趋势，不作为分类学模式标本。"
        ),
        "prototype_status": "standardized_multimodal_atlas",
        "atlas_version": 2,
        "mode_count": discovery["selected_k"],
        "mode_selection": {
            "selected_k": discovery["selected_k"],
            "silhouette": discovery["silhouette"],
            "minimum_cluster_size": discovery["minimum_cluster_size"],
            "candidate_scores": discovery["candidate_scores"],
        },
        "feature_cache_hit": feature_cache_hit,
        "suspicious_count": int(suspicious_count),
        "display_eligible_count": int(sum(
            row["metrics"].get("display_candidate_eligible", False)
            for row in visual_rows
        )),
        "aggregate": aggregate,
        "observations": observations,
        "prototype_board": board,
        "evidence_images": evidence_images,
        "mean_model_similarity": float(np.mean([
            row["model_similarity"] for row in visual_rows
        ])),
        "model_similarity_p10": float(np.percentile([
            row["model_similarity"] for row in visual_rows
        ], 10)),
    }


_COMPARISON_TRAITS = {
    "foreground_ratio": ("前景面积占比", "percent"),
    "bbox_area_ratio": ("前景外接框面积占比", "percent"),
    "bbox_aspect_ratio": ("前景外接框长宽比", "number"),
    "center_offset": ("主体重心偏移", "number"),
    "masked_brightness": ("前景亮度", "number"),
    "masked_saturation": ("前景颜色离散度", "number"),
    "quality_score": ("分割质量分", "percent"),
    "translucent_fraction": ("半透明前景占比", "percent"),
}


def _bootstrap_median_difference(values_a, values_b, seed, iterations=600):
    """Estimate a deterministic percentile interval for median(A) - median(B)."""
    values_a = np.asarray(values_a, dtype=np.float64)
    values_b = np.asarray(values_b, dtype=np.float64)
    if not len(values_a) or not len(values_b):
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    differences = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        sample_a = rng.choice(values_a, size=len(values_a), replace=True)
        sample_b = rng.choice(values_b, size=len(values_b), replace=True)
        differences[index] = np.median(sample_a) - np.median(sample_b)
    low, high = np.percentile(differences, [2.5, 97.5])
    return float(low), float(high)


def _cliffs_delta(values_a, values_b):
    """Return Cliff's delta without constructing an N by M comparison matrix."""
    values_a = np.asarray(values_a, dtype=np.float64)
    values_b = np.sort(np.asarray(values_b, dtype=np.float64))
    if not len(values_a) or not len(values_b):
        return 0.0
    greater = sum(np.searchsorted(values_b, value, side="left") for value in values_a)
    smaller = sum(
        len(values_b) - np.searchsorted(values_b, value, side="right")
        for value in values_a
    )
    return float((greater - smaller) / (len(values_a) * len(values_b)))


def _effect_magnitude(delta):
    absolute = abs(delta)
    if absolute < 0.147:
        return "可忽略"
    if absolute < 0.33:
        return "小"
    if absolute < 0.474:
        return "中等"
    return "大"


def _normalized_prototypes(tax_id):
    expected_bytes = EMBEDDING_DIM * 4
    rows = [
        row for row in get_all_cluster_prototypes()
        if row[0] == tax_id and row[4] and len(row[4]) == expected_bytes
    ]
    if not rows:
        return [], np.empty((0, EMBEDDING_DIM), dtype=np.float32)
    rows = sorted(rows, key=lambda row: row[3])
    vectors = np.stack([
        np.frombuffer(row[4], dtype=np.float32).copy()
        for row in rows
    ])
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
    return rows, vectors


def _comparison_image_payload(row, own_similarity, other_similarity, margin):
    original_preview, segmented_preview = _preview_pair(row["orig_path"], row["seg_path"])
    return {
        "image_id": row["image_id"],
        "own_similarity": float(own_similarity),
        "other_similarity": float(other_similarity),
        "margin": float(margin),
        "quality_score": float(row["metrics"].get("quality_score", 0.0)),
        "suspicious": bool(row["metrics"].get("suspicious", False)),
        "original_preview_base64": original_preview,
        "segmented_preview_base64": segmented_preview,
    }


@app.get("/api/evidence/compare")
def compare_taxa(tax_id_a: int, tax_id_b: int, sensitivity: int = 70):
    """Compare two taxa using current-gallery evidence and the current model."""
    if tax_id_a == tax_id_b:
        raise HTTPException(status_code=422, detail="请选择两个不同的类群。")
    if (
        training_state["is_training"]
        or appearance_state["is_training"]
        or ssl_state["is_running"]
        or segmentation_state["is_running"]
    ):
        raise HTTPException(status_code=503, detail="训练或重分割正在占用计算资源。")
    require_trained_model()

    taxon_lookup = _taxon_lookup()
    taxon_a = taxon_lookup.get(tax_id_a)
    taxon_b = taxon_lookup.get(tax_id_b)
    if taxon_a is None or taxon_b is None:
        raise HTTPException(status_code=404, detail="至少有一个类群记录不存在。")

    records_a = [
        row for row in get_image_records_by_tax(tax_id_a)
        if os.path.exists(row[2]) and os.path.exists(row[3])
    ]
    records_b = [
        row for row in get_image_records_by_tax(tax_id_b)
        if os.path.exists(row[2]) and os.path.exists(row[3])
    ]
    if not records_a or not records_b:
        raise HTTPException(status_code=404, detail="至少有一个类群没有可用图像。")

    sensitivity = min(max(int(sensitivity), 0), 100)

    def visual_rows(records):
        rows = []
        for image_id, _, orig_path, seg_path in records:
            rows.append({
                "image_id": image_id,
                "orig_path": orig_path,
                "seg_path": seg_path,
                "metrics": _visual_evidence_metrics(orig_path, seg_path, sensitivity),
            })
        return rows

    visual_a = visual_rows(records_a)
    visual_b = visual_rows(records_b)

    if not gpu_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="GPU 正在执行其他任务。")
    try:
        features_a = F.normalize(_extract_record_features(records_a), p=2, dim=1).numpy()
        features_b = F.normalize(_extract_record_features(records_b), p=2, dim=1).numpy()
    finally:
        gpu_lock.release()

    center_a = features_a.mean(axis=0)
    center_b = features_b.mean(axis=0)
    center_a /= max(float(np.linalg.norm(center_a)), 1e-8)
    center_b /= max(float(np.linalg.norm(center_b)), 1e-8)
    centroid_similarity = float(np.clip(center_a @ center_b, -1.0, 1.0))

    own_a = features_a @ center_a
    other_a = features_a @ center_b
    own_b = features_b @ center_b
    other_b = features_b @ center_a
    margins_a = own_a - other_a
    margins_b = own_b - other_b
    separation_a = float(np.mean(margins_a > 0.0))
    separation_b = float(np.mean(margins_b > 0.0))

    embedding = {
        "centroid_cosine_similarity": centroid_similarity,
        "a": {
            "sample_count": len(features_a),
            "within_class_compactness": float(np.mean(own_a)),
            "gallery_separation_rate": separation_a,
            "mean_margin": float(np.mean(margins_a)),
            "median_margin": float(np.median(margins_a)),
        },
        "b": {
            "sample_count": len(features_b),
            "within_class_compactness": float(np.mean(own_b)),
            "gallery_separation_rate": separation_b,
            "mean_margin": float(np.mean(margins_b)),
            "median_margin": float(np.median(margins_b)),
        },
        "scope": "分离率和边界差值来自参与当前图库比较的图像，不是留出测试集准确率。",
    }

    trait_rows = []
    for trait_index, (key, (label, display)) in enumerate(_COMPARISON_TRAITS.items()):
        values_a = np.asarray([row["metrics"][key] for row in visual_a], dtype=np.float64)
        values_b = np.asarray([row["metrics"][key] for row in visual_b], dtype=np.float64)
        median_a = float(np.median(values_a))
        median_b = float(np.median(values_b))
        difference = median_a - median_b
        ci_low, ci_high = _bootstrap_median_difference(
            values_a,
            values_b,
            seed=tax_id_a * 100003 + tax_id_b * 1009 + trait_index,
        )
        delta = _cliffs_delta(values_a, values_b)
        trait_rows.append({
            "key": key,
            "label": label,
            "display": display,
            "a_median": median_a,
            "a_p10": float(np.percentile(values_a, 10)),
            "a_p90": float(np.percentile(values_a, 90)),
            "b_median": median_b,
            "b_p10": float(np.percentile(values_b, 10)),
            "b_p90": float(np.percentile(values_b, 90)),
            "median_difference_a_minus_b": difference,
            "difference_ci95_low": ci_low,
            "difference_ci95_high": ci_high,
            "cliffs_delta": delta,
            "effect_magnitude": _effect_magnitude(delta),
        })

    prototype_rows_a, prototypes_a = _normalized_prototypes(tax_id_a)
    prototype_rows_b, prototypes_b = _normalized_prototypes(tax_id_b)
    prototype_evidence = {
        "status": "available" if len(prototypes_a) and len(prototypes_b) else "incomplete",
        "a_count": len(prototypes_a),
        "b_count": len(prototypes_b),
        "a_sample_counts": [int(row[5]) for row in prototype_rows_a],
        "b_sample_counts": [int(row[5]) for row in prototype_rows_b],
        "matrix": [],
        "strongest_match": None,
        "least_shared_a": None,
        "least_shared_b": None,
    }
    if len(prototypes_a) and len(prototypes_b):
        prototype_matrix = np.clip(prototypes_a @ prototypes_b.T, -1.0, 1.0)
        strongest_a, strongest_b = np.unravel_index(
            int(np.argmax(prototype_matrix)), prototype_matrix.shape
        )
        a_cross_max = prototype_matrix.max(axis=1)
        b_cross_max = prototype_matrix.max(axis=0)
        least_shared_a = int(np.argmin(a_cross_max))
        least_shared_b = int(np.argmin(b_cross_max))
        prototype_evidence.update({
            "matrix": prototype_matrix.tolist(),
            "strongest_match": {
                "a_prototype": int(strongest_a) + 1,
                "b_prototype": int(strongest_b) + 1,
                "similarity": float(prototype_matrix[strongest_a, strongest_b]),
            },
            "least_shared_a": {
                "prototype": least_shared_a + 1,
                "best_cross_similarity": float(a_cross_max[least_shared_a]),
            },
            "least_shared_b": {
                "prototype": least_shared_b + 1,
                "best_cross_similarity": float(b_cross_max[least_shared_b]),
            },
        })

    representative_a = [
        _comparison_image_payload(visual_a[index], own_a[index], other_a[index], margins_a[index])
        for index in np.argsort(-own_a)[:3]
    ]
    representative_b = [
        _comparison_image_payload(visual_b[index], own_b[index], other_b[index], margins_b[index])
        for index in np.argsort(-own_b)[:3]
    ]
    boundary_a_index = int(np.argmin(margins_a))
    boundary_b_index = int(np.argmin(margins_b))

    average_separation = (separation_a + separation_b) / 2.0
    minimum_median_margin = min(float(np.median(margins_a)), float(np.median(margins_b)))
    if average_separation >= 0.85 and minimum_median_margin > 0.03:
        embedding_text = "当前图库中的两组嵌入大多可由各自类群中心分开。"
    elif average_separation >= 0.65 and minimum_median_margin > 0.0:
        embedding_text = "当前图库中的两组嵌入存在可辨方向，但仍有明显交叠或边界样本。"
    else:
        embedding_text = "当前图库中的两组嵌入交叠较强，单凭当前模型不宜作稳定区分。"

    observable_traits = [
        row for row in trait_rows
        if row["key"] not in {"quality_score", "translucent_fraction"}
    ]
    strongest_traits = sorted(
        observable_traits, key=lambda row: abs(row["cliffs_delta"]), reverse=True
    )[:3]
    meaningful_traits = [row for row in strongest_traits if abs(row["cliffs_delta"]) >= 0.147]
    if meaningful_traits:
        trait_fragments = [
            f"{row['label']}（{'A 较高' if row['median_difference_a_minus_b'] > 0 else 'B 较高'}，"
            f"效应量{row['effect_magnitude']}）"
            for row in meaningful_traits
        ]
        trait_text = "当前图库中相对更明显的图像差异为：" + "、".join(trait_fragments) + "。"
    else:
        trait_text = "当前图库的基础轮廓、位置和颜色统计中，没有出现稳定的大幅差异。"

    summary = [
        {
            "title": "模型嵌入",
            "text": f"{embedding_text} 两个图库中心的余弦相似度为 {centroid_similarity:.4f}。",
        },
        {
            "title": "可观测图像证据",
            "text": trait_text + " 这些差异也可能受拍摄、栽培状态和分割质量影响。",
        },
    ]
    if prototype_evidence["status"] == "available":
        strongest = prototype_evidence["strongest_match"]
        summary.append({
            "title": "子原型对应",
            "text": (
                f"最接近的是 A 子原型 {strongest['a_prototype']} 与 B 子原型 "
                f"{strongest['b_prototype']}，余弦相似度 {strongest['similarity']:.4f}；"
                "其余配对可用于观察两个类群内部模式是否一一对应。"
            ),
        })
    else:
        summary.append({
            "title": "子原型对应",
            "text": "至少一个类群尚无当前模型子原型，因此不生成子原型配对结论。",
        })

    suspicious_a = sum(row["metrics"].get("suspicious", False) for row in visual_a)
    suspicious_b = sum(row["metrics"].get("suspicious", False) for row in visual_b)
    warnings = []
    if len(visual_a) < 5 or len(visual_b) < 5:
        warnings.append("至少一个类群少于 5 张可用图片，区间和效应量可能不稳定。")
    if suspicious_a / len(visual_a) > 0.25 or suspicious_b / len(visual_b) > 0.25:
        warnings.append("至少一个类群有超过四分之一的图像被分割质量规则标记，形态统计需谨慎解读。")
    if prototype_evidence["status"] != "available":
        warnings.append("子原型证据不完整；完成包含这两个类群的训练后才能比较其内部原型模式。")
    if average_separation < 0.65:
        warnings.append("图库内分离率偏低，边界样本不应被表述为可靠的物种诊断特征。")

    return {
        "taxon_a": taxon_a,
        "taxon_b": taxon_b,
        "scope": "报告只比较当前图库、当前分割结果和当前模型嵌入，不代表遗传亲缘、演化方向或植物学诊断。",
        "sensitivity": sensitivity,
        "embedding": embedding,
        "summary": summary,
        "traits": trait_rows,
        "sub_prototypes": prototype_evidence,
        "representative_images": {
            "a": representative_a,
            "b": representative_b,
        },
        "boundary_images": {
            "a": _comparison_image_payload(
                visual_a[boundary_a_index], own_a[boundary_a_index],
                other_a[boundary_a_index], margins_a[boundary_a_index],
            ),
            "b": _comparison_image_payload(
                visual_b[boundary_b_index], own_b[boundary_b_index],
                other_b[boundary_b_index], margins_b[boundary_b_index],
            ),
        },
        "segmentation_quality": {
            "a_suspicious": suspicious_a,
            "b_suspicious": suspicious_b,
            "a_total": len(visual_a),
            "b_total": len(visual_b),
        },
        "warnings": warnings,
    }


@app.get("/api/evolution/network")
def plot_phenotype_network(k: int = 2):
    """Build a phenotype similarity network, not a claim of gene flow."""
    if nx is None:
        raise HTTPException(status_code=503, detail="网络分析依赖 networkx，当前环境未安装。")
    k = min(max(int(k), 1), 5)
    cluster_rows = [
        r for r in get_all_cluster_prototypes()
        if r[4] and len(r[4]) == EMBEDDING_DIM * 4
    ]
    if not cluster_rows:
        raise HTTPException(status_code=400, detail="尚未建立可用于网络分析的原型。")
    grouped = defaultdict(list)
    for row in cluster_rows:
        grouped[row[0]].append(np.frombuffer(row[4], dtype=np.float32).copy())
    taxon_meta = _taxon_lookup()
    distribution = get_database_overview().get("distribution", [])
    image_counts = {row["id"]: row["image_count"] for row in distribution}
    tax_ids = sorted(tax_id for tax_id in grouped if tax_id in taxon_meta)
    if len(tax_ids) < 3:
        raise HTTPException(status_code=400, detail="网络节点不足 3 个。")

    features = []
    for tax_id in tax_ids:
        center = np.mean(grouped[tax_id], axis=0)
        center /= max(np.linalg.norm(center), 1e-8)
        features.append(center)
    features = np.stack(features)
    similarity = np.clip(features @ features.T, -1.0, 1.0)
    np.fill_diagonal(similarity, -1.0)
    neighbor_sets = []
    edge_pairs = set()
    for index in range(len(tax_ids)):
        nearest = [int(neighbor) for neighbor in np.argsort(-similarity[index])[:k]]
        neighbor_sets.append(set(nearest))
        for neighbor in nearest:
            edge_pairs.add(tuple(sorted((index, int(neighbor)))))

    distance = np.clip(1.0 - np.clip(features @ features.T, -1.0, 1.0), 0.0, 2.0)
    mds = MDS(n_components=2, dissimilarity="precomputed", random_state=42, n_init=1, max_iter=300)
    coords = mds.fit_transform(distance)
    coord_min = coords.min(axis=0)
    coord_span = np.maximum(coords.max(axis=0) - coord_min, 1e-8)
    normalized_coords = (coords - coord_min) / coord_span
    graph = nx.Graph()
    graph.add_nodes_from(range(len(tax_ids)))
    graph.add_edges_from(edge_pairs)
    species = [taxon_meta[tax_id]["species"] for tax_id in tax_ids]
    unique_species = sorted(set(species))
    species_index = {name: index for index, name in enumerate(unique_species)}
    cross_degree = {
        index: sum(species[index] != species[neighbor] for neighbor in graph.neighbors(index))
        for index in range(len(tax_ids))
    }

    fig, ax = plt.subplots(figsize=(13, 9))
    cmap = plt.get_cmap("gist_ncar")
    color_map = {name: cmap(index / max(len(unique_species), 1)) for index, name in enumerate(unique_species)}
    pos = {index: coords[index] for index in range(len(tax_ids))}
    same_edges = []
    cross_edges = []
    for left, right in graph.edges:
        (same_edges if species[left] == species[right] else cross_edges).append((left, right))
    nx.draw_networkx_edges(graph, pos, edgelist=same_edges, ax=ax, edge_color="#aab2bd", alpha=0.35, width=0.8)
    nx.draw_networkx_edges(graph, pos, edgelist=cross_edges, ax=ax, edge_color="#e76f51", alpha=0.75, width=1.4)
    node_colors = [color_map[name] for name in species]
    node_sizes = [45 + 3 * np.sqrt(max(image_counts.get(tax_id, 1), 1)) for tax_id in tax_ids]
    nx.draw_networkx_nodes(graph, pos, ax=ax, node_color=node_colors, node_size=node_sizes, edgecolors="white", linewidths=0.6)
    labels = {index: str(tax_ids[index]) for index in range(len(tax_ids))}
    nx.draw_networkx_labels(graph, pos, labels=labels, ax=ax, font_size=5)
    for species_name in unique_species:
        ax.scatter([], [], color=color_map[species_name], s=35, label=species_name.replace("Haworthia ", ""))
    ax.legend(title="物种颜色", fontsize=6, title_fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, ncol=1)
    ax.set_title(f"表型相似度网络 · 每节点保留 {k} 条近邻边\n红边表示跨物种表型相似，不代表已证实的基因流")
    ax.axis("off")
    fig.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    image_base64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    nodes = []
    for index, tax_id in enumerate(tax_ids):
        meta = taxon_meta[tax_id]
        nodes.append({
            "tax_id": tax_id,
            "label": f"{meta['species']} - {meta['variant']}",
            "short_label": f"{meta['species'].replace('Haworthia ', 'H. ')} · {meta['variant']}",
            "species": meta["species"],
            "variant": meta["variant"],
            "species_index": species_index[meta["species"]],
            "image_count": image_counts.get(tax_id, 0),
            "degree": int(graph.degree(index)),
            "cross_species_degree": int(cross_degree[index]),
            "x": float(normalized_coords[index, 0]),
            "y": float(normalized_coords[index, 1]),
        })

    edges = []
    for left, right in sorted(edge_pairs):
        edges.append({
            "source": tax_ids[left],
            "target": tax_ids[right],
            "similarity": float(similarity[left, right]),
            "cross_species": species[left] != species[right],
            "mutual_neighbor": (
                right in neighbor_sets[left] and left in neighbor_sets[right]
            ),
        })

    relationships = []
    relationship_limit = min(12, len(tax_ids) - 1)
    for source_index, source_tax_id in enumerate(tax_ids):
        for rank, target_index in enumerate(
            np.argsort(-similarity[source_index])[:relationship_limit], start=1
        ):
            target_index = int(target_index)
            target_tax_id = tax_ids[target_index]
            same_species = species[source_index] == species[target_index]
            pair = tuple(sorted((source_index, target_index)))
            relationships.append({
                "source_tax_id": source_tax_id,
                "source_label": nodes[source_index]["label"],
                "target_tax_id": target_tax_id,
                "target_label": nodes[target_index]["label"],
                "target_species": species[target_index],
                "target_variant": taxon_meta[target_tax_id]["variant"],
                "target_image_count": image_counts.get(target_tax_id, 0),
                "rank": rank,
                "similarity": float(similarity[source_index, target_index]),
                "relationship": "同物种" if same_species else "跨物种",
                "same_species": same_species,
                "edge_in_network": pair in edge_pairs,
                "mutual_neighbor": (
                    target_index in neighbor_sets[source_index]
                    and source_index in neighbor_sets[target_index]
                ),
            })

    bridge_rows = []
    for index, tax_id in enumerate(tax_ids):
        cross_similarities = [
            float(similarity[index, neighbor])
            for neighbor in graph.neighbors(index)
            if species[index] != species[neighbor]
        ]
        bridge_rows.append({
            "tax_id": tax_id,
            "label": f"{taxon_meta[tax_id]['species']} - {taxon_meta[tax_id]['variant']}",
            "species": taxon_meta[tax_id]["species"],
            "image_count": image_counts.get(tax_id, 0),
            "degree": int(graph.degree(index)),
            "cross_species_degree": int(cross_degree[index]),
            "strongest_cross_similarity": max(cross_similarities) if cross_similarities else 0.0,
            "strongest_cross_neighbor": next((
                nodes[neighbor]["label"]
                for neighbor in sorted(
                    graph.neighbors(index),
                    key=lambda value: similarity[index, value],
                    reverse=True,
                )
                if species[index] != species[neighbor]
            ), ""),
        })
    bridge_rows.sort(key=lambda row: (row["cross_species_degree"], row["strongest_cross_similarity"]), reverse=True)
    return {
        "image_base64": image_base64,
        "node_count": len(tax_ids),
        "edge_count": len(edge_pairs),
        "k": k,
        "interpretation": "这是基于当前模型原型的表型相似度网络。跨物种连接可用于发现桥接表型，但不能单独证明基因流、亲本关系或演化方向。",
        "nodes": nodes,
        "edges": edges,
        "relationships": relationships,
        "bridges": bridge_rows[:30],
    }


# ==========================================
# 替换路由 2: 气质逆向解码 (以去背图像作为热力图底板)
# ==========================================
@app.post("/api/inference/decode")
async def decode_temperament(
        file: UploadFile = File(...),
        segmentation_mode: str = Form("adaptive"),
        segmentation_sensitivity: int = Form(70),
):
    if (
        training_state["is_training"]
        or appearance_state["is_training"]
        or ssl_state["is_running"]
        or segmentation_state["is_running"]
    ):
        raise HTTPException(status_code=503, detail="引擎繁忙，无法执行自注意力追踪。")
    require_trained_model()
    require_segmentation_models()

    if segmentation_mode not in segmentation_engine.MODES:
        raise HTTPException(status_code=422, detail="未知分割模式。")
    segmentation_sensitivity = min(max(segmentation_sensitivity, 0), 100)

    image_bytes = await file.read()
    img_orig = _open_rgb_with_exif(image_bytes)
    segmented = remove_background(
        img_orig, segmentation_mode, segmentation_sensitivity
    )
    img_tensor_ready, _ = val_transforms.prepare_pil(segmented, bg_color=(0, 0, 0))
    tensor_in, foreground_mask = val_transforms.apply_with_mask(segmented)
    tensor_in = tensor_in.unsqueeze(0).to(DEVICE)
    foreground_mask = foreground_mask.unsqueeze(0).to(DEVICE)

    global model
    model.eval()
    with gpu_lock:
        with torch.no_grad():
            # 正确请求掩膜与门控张量，接收 3 个返回值
            _, masks, gates = model(
                tensor_in, fg_mask=foreground_mask, return_masks=True
            )

    masks = F.interpolate(masks, size=img_tensor_ready.size[::-1], mode='bilinear', align_corners=False)[0].cpu().numpy()
    gates = [g.item() for g in gates]

    fig, axes = plt.subplots(1, 4, figsize=(10.8, 2.8))
    img_gray = np.array(img_tensor_ready).mean(axis=-1)

    for i in range(4):
        # 此时的 img_gray 已无背景干扰，土壤区域为纯黑 (0)
        axes[i].imshow(img_gray, cmap='gray')
        axes[i].imshow(masks[i], cmap='jet', alpha=0.4)
        axes[i].set_title(f"区域{i + 1}（门控{gates[i]:.3f}）", fontsize=9)
        axes[i].axis('off')

    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=150)
    plt.close(fig)
    buf.seek(0)
    return Response(content=buf.getvalue(), media_type="image/png")


@app.post("/api/inference/manifold_explain")
async def explain_single_plant_manifold(
        file: UploadFile = File(...),
        segmentation_mode: str = Form("adaptive"),
        segmentation_sensitivity: int = Form(70),
        compare_tax_id: int = Form(-1),
):
    if (
        training_state["is_training"]
        or appearance_state["is_training"]
        or ssl_state["is_running"]
        or segmentation_state["is_running"]
    ):
        raise HTTPException(status_code=503, detail="GPU正在执行后台任务，请稍后再试。")
    require_trained_model()
    require_segmentation_models()

    if segmentation_mode not in segmentation_engine.MODES:
        raise HTTPException(status_code=422, detail="未知分割模式。")
    segmentation_sensitivity = min(max(segmentation_sensitivity, 0), 100)

    image_bytes = await file.read()
    img_orig = _open_rgb_with_exif(image_bytes)
    segmented = remove_background(
        img_orig, segmentation_mode, segmentation_sensitivity
    )
    cmp_id = int(compare_tax_id) if int(compare_tax_id) > 0 else None

    global model
    with gpu_lock:
        result = manifold_interpreter.explain_single_plant(
            model=model,
            device=DEVICE,
            segmented_rgba=segmented,
            compare_tax_id=cmp_id,
            model_path=MODEL_PATH,
        )
    result.pop("figure_png_bytes", None)
    return result


@app.get("/api/manifold/nonconvex_summary")
def get_manifold_nonconvex_summary():
    if (
        training_state["is_training"]
        or appearance_state["is_training"]
        or ssl_state["is_running"]
        or segmentation_state["is_running"]
    ):
        raise HTTPException(status_code=503, detail="引擎繁忙，请稍后再试。")
    require_trained_model()
    global model
    with gpu_lock:
        return manifold_interpreter.summarize_species_nonconvexity(
            model=model,
            device=DEVICE,
            model_path=MODEL_PATH,
        )


@app.get("/api/manifold/geodesic_vs_chord")
def get_manifold_geodesic_vs_chord(tax_a_id: int, tax_b_id: int):
    if (
        training_state["is_training"]
        or appearance_state["is_training"]
        or ssl_state["is_running"]
        or segmentation_state["is_running"]
    ):
        raise HTTPException(status_code=503, detail="引擎繁忙，请稍后再试。")
    require_trained_model()
    global model
    try:
        with gpu_lock:
            result = manifold_interpreter.explain_geodesic_vs_chord(
                model=model,
                device=DEVICE,
                tax_a_id=int(tax_a_id),
                tax_b_id=int(tax_b_id),
                model_path=MODEL_PATH,
            )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    result.pop("figure_png_bytes", None)
    return result


def get_existing_segmentation_metrics(seg_path, sensitivity):
    with Image.open(seg_path) as segmented:
        if "A" not in segmented.getbands():
            alpha = Image.new("L", segmented.size, 255)
        else:
            alpha = segmented.getchannel("A")
        return segmentation_engine.analyze_alpha(alpha, sensitivity)


def _save_resegment_checkpoint(payload: dict):
    try:
        with resegment_state_file_lock:
            RESEGMENT_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = RESEGMENT_STATE_PATH.with_suffix(".tmp")
            tmp_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp_path, RESEGMENT_STATE_PATH)
    except OSError:
        pass


def _sync_completed_from_backup(
    backup_path: str,
    seg_name_to_id: dict[str, int],
    completed_set: set[int],
):
    if not backup_path:
        return
    bdir = Path(backup_path)
    if not bdir.is_dir():
        return
    img_root = Path(IMG_DIR)
    for bf in bdir.glob("*_seg.png"):
        iid = seg_name_to_id.get(bf.name)
        if iid is None or iid in completed_set:
            continue
        lf = img_root / bf.name
        try:
            if lf.exists() and lf.stat().st_mtime > bf.stat().st_mtime + 1.0:
                completed_set.add(iid)
        except OSError:
            continue


def _discover_resumable_resegment() -> dict | None:
    """
    Locate an unfinished batch resegmentation checkpoint, or automatically reconstruct
    progress from the latest backups/segmentation_* directory if a prior run was interrupted.
    """
    records = get_all_image_records()
    valid_records = {
        int(iid): (op, sp)
        for iid, op, sp in records
        if os.path.exists(op) and os.path.exists(sp)
    }
    if not valid_records:
        return None
    seg_name_to_id = {Path(sp).name: iid for iid, (_, sp) in valid_records.items()}

    completed_backup_paths: set[str] = set()
    if RESEGMENT_STATE_PATH.is_file():
        try:
            saved = json.loads(RESEGMENT_STATE_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = None
        if isinstance(saved, dict):
            saved_status = saved.get("status", "")
            saved_bpath = str(saved.get("backup_path", ""))
            if saved_status == "completed":
                if saved_bpath:
                    completed_backup_paths.add(saved_bpath)
            else:
                target_ids = [
                    int(i) for i in saved.get("target_ids", [])
                    if int(i) in valid_records
                ]
                completed_set = {
                    int(i) for i in saved.get("completed_ids", [])
                    if int(i) in valid_records
                }
                _sync_completed_from_backup(saved_bpath, seg_name_to_id, completed_set)
                remaining_ids = [i for i in target_ids if i not in completed_set]
                if target_ids and remaining_ids and len(completed_set) > 0:
                    return {
                        "available": True,
                        "mode": saved.get("mode", "adaptive"),
                        "sensitivity": int(saved.get("sensitivity", 70)),
                        "scope": saved.get("scope", "all"),
                        "backup_path": saved_bpath,
                        "target_ids": target_ids,
                        "completed_ids": sorted(completed_set),
                        "completed_count": len(target_ids) - len(remaining_ids),
                        "total_count": len(target_ids),
                        "remaining_count": len(remaining_ids),
                        "recovered": int(saved.get("recovered", 0)),
                        "failed": int(saved.get("failed", 0)),
                    }

    # Automatic fallback: inspect latest backups/segmentation_* directory from interrupted legacy runs
    backups_root = Path("backups")
    if backups_root.is_dir():
        seg_dirs = sorted(
            (d for d in backups_root.glob("segmentation_*") if d.is_dir()),
            key=lambda d: d.name,
            reverse=True,
        )
        for bdir in seg_dirs[:2]:
            resolved_bdir = str(bdir.resolve())
            if resolved_bdir in completed_backup_paths:
                break
            target_set: set[int] = set()
            for bf in bdir.glob("*_seg.png"):
                iid = seg_name_to_id.get(bf.name)
                if iid is not None:
                    target_set.add(iid)
            if not target_set:
                continue
            target_ids = sorted(target_set)
            completed_set: set[int] = set()
            _sync_completed_from_backup(resolved_bdir, seg_name_to_id, completed_set)
            if 0 < len(completed_set) < len(target_ids):
                inferred_scope = (
                    "all" if len(target_ids) >= int(0.8 * len(valid_records)) else "suspicious"
                )
                return {
                    "available": True,
                    "mode": "adaptive",
                    "sensitivity": 70,
                    "scope": inferred_scope,
                    "backup_path": resolved_bdir,
                    "target_ids": target_ids,
                    "completed_ids": sorted(completed_set),
                    "completed_count": len(completed_set),
                    "total_count": len(target_ids),
                    "remaining_count": len(target_ids) - len(completed_set),
                    "recovered": 0,
                    "failed": 0,
                }
            break
    return None


def background_resegment(req: ResegmentRequest):
    if not gpu_lock.acquire(blocking=False):
        segmentation_state.update({
            "is_running": False,
            "stop_requested": False,
            "status": "failed",
            "message": "计算资源已被锁定。",
            "eta_seconds": None,
        })
        return

    try:
        records = get_all_image_records()
        record_map = {
            int(iid): (int(iid), orig_path, seg_path)
            for iid, orig_path, seg_path in records
            if os.path.exists(orig_path) and os.path.exists(seg_path)
        }

        resumed_info = _discover_resumable_resegment() if req.resume else None
        if resumed_info is not None:
            target_ids = [iid for iid in resumed_info["target_ids"] if iid in record_map]
            completed_set = {
                iid for iid in resumed_info["completed_ids"] if iid in record_map
            }
            backup_path_str = resumed_info["backup_path"]
            prior_recovered = int(resumed_info.get("recovered", 0))
            prior_failed = int(resumed_info.get("failed", 0))
            pending_records = [
                record_map[iid] for iid in target_ids if iid not in completed_set
            ]
            total_targets = len(target_ids)
            already_done = total_targets - len(pending_records)
            segmentation_state.update({
                "status": "running",
                "stop_requested": False,
                "current": already_done,
                "total": total_targets,
                "processed": already_done,
                "recovered": prior_recovered,
                "failed": prior_failed,
                "backup_path": backup_path_str,
                "eta_seconds": None,
                "message": (
                    f"已从断点恢复：跳过已完成{already_done}张，剩余{len(pending_records)}张待处理..."
                ),
            })
        else:
            targets_raw = []
            for iid in sorted(record_map):
                rec = record_map[iid]
                _, _, seg_path = rec
                if req.scope == "all":
                    targets_raw.append(rec)
                else:
                    metrics = get_existing_segmentation_metrics(seg_path, req.sensitivity)
                    if metrics["suspicious"]:
                        targets_raw.append(rec)

            target_ids = [rec[0] for rec in targets_raw]
            completed_set = set()
            pending_records = targets_raw
            total_targets = len(target_ids)
            backup_path_str = ""
            segmentation_state.update({
                "status": "running",
                "stop_requested": False,
                "current": 0,
                "total": total_targets,
                "processed": 0,
                "recovered": 0,
                "failed": 0,
                "backup_path": "",
                "eta_seconds": None,
                "message": f"已筛选{total_targets}张图像，正在准备备份与重分割...",
            })

            if req.backup_existing and pending_records:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                backup_dir = Path("backups") / f"segmentation_{timestamp}"
                backup_dir.mkdir(parents=True, exist_ok=False)
                for _, _, seg_path in pending_records:
                    shutil.copy2(seg_path, backup_dir / Path(seg_path).name)
                backup_path_str = str(backup_dir.resolve())
                segmentation_state["backup_path"] = backup_path_str

        def _persist_ckpt(status_val: str):
            _save_resegment_checkpoint({
                "status": status_val,
                "mode": req.mode,
                "sensitivity": int(req.sensitivity),
                "scope": req.scope,
                "backup_path": backup_path_str,
                "target_ids": target_ids,
                "completed_ids": sorted(completed_set),
                "recovered": int(segmentation_state["recovered"]),
                "failed": int(segmentation_state["failed"]),
                "updated_at": datetime.now().isoformat(timespec="seconds"),
            })

        _persist_ckpt("running")

        ema_sec_per_img = None
        stopped_early = False
        for step_idx, (image_id, orig_path, seg_path) in enumerate(pending_records, 1):
            if segmentation_state.get("stop_requested", False):
                stopped_early = True
                break

            t_img0 = time.monotonic()
            cur_num = len(completed_set) + 1
            remaining_now = max(0, total_targets - len(completed_set))
            eta_val = (
                int(round(ema_sec_per_img * remaining_now))
                if ema_sec_per_img is not None
                else None
            )
            eta_suffix = (
                f"（预计剩余约{max(1, round(eta_val / 60))}分钟）"
                if eta_val and eta_val >= 45
                else (f"（预计剩余{eta_val}秒）" if eta_val else "")
            )
            segmentation_state.update({
                "current": min(cur_num, total_targets),
                "eta_seconds": eta_val,
                "message": f"正在重分割{min(cur_num, total_targets)}/{total_targets}{eta_suffix}",
            })
            temporary_path = Path(seg_path).with_suffix(".new.png")
            try:
                old_metrics = get_existing_segmentation_metrics(seg_path, req.sensitivity)
                image = _open_rgb_with_exif(orig_path)
                segmented, new_metrics = remove_background(
                    image, req.mode, req.sensitivity, return_metrics=True
                )
                segmented.save(temporary_path, format="PNG")
                os.replace(temporary_path, seg_path)
                completed_set.add(int(image_id))
                segmentation_state["processed"] = len(completed_set)
                if (
                    new_metrics.get("recovery_used", False)
                    and new_metrics.get("quality_score", 0.0)
                    > old_metrics.get("quality_score", 0.0) + 0.02
                ):
                    segmentation_state["recovered"] += 1
            except Exception:
                segmentation_state["failed"] += 1
                if temporary_path.exists():
                    temporary_path.unlink()

            dt_img = max(0.01, time.monotonic() - t_img0)
            ema_sec_per_img = (
                dt_img
                if ema_sec_per_img is None
                else (0.85 * ema_sec_per_img + 0.15 * dt_img)
            )
            if step_idx % 10 == 0:
                _persist_ckpt("running")

        _clear_preview_cache()
        if stopped_early:
            _persist_ckpt("stopped")
            rem_after = max(0, total_targets - len(completed_set))
            segmentation_state.update({
                "status": "stopped",
                "eta_seconds": None,
                "message": (
                    f"已暂停并保存重分割断点：已完成{len(completed_set)}/{total_targets}张，"
                    f"剩余{rem_after}张可随时继续。"
                ),
            })
        else:
            _persist_ckpt("completed")
            segmentation_state.update({
                "status": "completed",
                "current": total_targets,
                "eta_seconds": None,
                "message": (
                    f"重分割完成：共处理{segmentation_state['processed']}张，"
                    f"宽容恢复{segmentation_state['recovered']}张，"
                    f"失败{segmentation_state['failed']}张。"
                ),
            })
            _record_operation(
                "bulk_resegment",
                item_count=max(segmentation_state["processed"], 1),
                details=(
                    f"范围：{req.scope}，模式：{req.mode}，灵敏度：{req.sensitivity}；"
                    f"完成{segmentation_state['processed']}张，"
                    f"失败{segmentation_state['failed']}张"
                ),
            )
    except Exception as exc:
        segmentation_state.update({
            "status": "failed",
            "eta_seconds": None,
            "message": str(exc),
        })
    finally:
        segmentation_state["is_running"] = False
        segmentation_state["stop_requested"] = False
        gpu_lock.release()


@app.post("/api/taxonomy/resegment")
def start_resegment(
        req: ResegmentRequest,
        background_tasks: BackgroundTasks,
):
    if (
        training_state["is_training"]
        or appearance_state["is_training"]
        or ssl_state["is_running"]
        or maintenance_state["is_running"]
    ):
        raise HTTPException(status_code=409, detail="训练或维护任务正在运行。")
    if segmentation_state["is_running"]:
        raise HTTPException(status_code=409, detail="已有重分割任务正在运行。")
    if not HAS_SEGMENTATION_MODELS:
        raise HTTPException(
            status_code=400,
            detail="服务端缺少 onnxruntime 或 IS-Net/U2Net 分割权重。",
        )

    segmentation_state.update({
        "is_running": True,
        "stop_requested": False,
        "status": "queued",
        "message": "正在从断点恢复重分割任务..." if req.resume else "重分割任务排队中...",
        "eta_seconds": None,
    })
    background_tasks.add_task(background_resegment, req)
    return {"message": "已从断点恢复重分割任务。" if req.resume else "重分割任务已启动。"}


@app.post("/api/taxonomy/resegment/stop")
def stop_resegment():
    if segmentation_state["is_running"]:
        segmentation_state["stop_requested"] = True
        return {"message": "已发送停止信号，当前这张图像分割完成后即自动保存断点。"}
    return {"message": "当前没有正在运行的重分割任务。"}


@app.get("/api/taxonomy/resegment/status")
def get_resegment_status():
    if segmentation_state["is_running"]:
        return {
            **segmentation_state,
            "checkpoint_available": False,
            "checkpoint_info": None,
        }
    ckpt_info = _discover_resumable_resegment()
    return {
        **segmentation_state,
        "checkpoint_available": ckpt_info is not None,
        "checkpoint_info": ckpt_info,
    }


@app.post("/api/taxonomy/resegment/restore")
def restore_segmentation_backup(req: SegmentationRestoreRequest):
    if (
        training_state["is_training"]
        or appearance_state["is_training"]
        or ssl_state["is_running"]
        or maintenance_state["is_running"]
        or segmentation_state["is_running"]
    ):
        raise HTTPException(status_code=409, detail="已有任务正在运行。")

    backup_root = (Path("backups").resolve())
    source = Path(req.backup_path).resolve()
    if backup_root not in source.parents or not source.name.startswith("segmentation_"):
        raise HTTPException(status_code=400, detail="备份路径不在合法的分割备份目录中。")
    if not source.is_dir():
        raise HTTPException(status_code=404, detail="分割备份目录不存在。")

    restored = 0
    for backup_file in source.glob("*_seg.png"):
        target = Path(IMG_DIR) / backup_file.name
        if target.exists():
            shutil.copy2(backup_file, target)
            restored += 1
    if RESEGMENT_STATE_PATH.exists():
        try:
            RESEGMENT_STATE_PATH.unlink()
        except OSError:
            pass
    _clear_preview_cache()
    _record_operation(
        "restore_segments",
        item_count=max(restored, 1),
        details=f"从分割备份恢复 {restored} 张图片",
    )
    return {"message": f"已从备份恢复 {restored} 张分割图。", "restored": restored}


def background_prototype_rebuild(req: PrototypeRequest):
    if not gpu_lock.acquire(blocking=False):
        maintenance_state.update({
            "is_running": False, "status": "failed", "message": "GPU 已被锁定"
        })
        return

    try:
        maintenance_state.update({
            "is_running": True,
            "status": "running",
            "message": "正在读取现有图像并重建多原型...",
        })
        class_count = rebuild_prototypes(
            model, DEVICE, req.prototypes_per_taxon, maintenance_state
        )
        maintenance_state.update({
            "status": "completed",
            "message": f"已为 {class_count} 个类群重建多原型。",
        })
    except Exception as exc:
        maintenance_state.update({"status": "failed", "message": str(exc)})
    finally:
        maintenance_state["is_running"] = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gpu_lock.release()


@app.post("/api/maintenance/rebuild-prototypes")
def start_prototype_rebuild(req: PrototypeRequest, background_tasks: BackgroundTasks):
    if (
        training_state["is_training"]
        or appearance_state["is_training"]
        or ssl_state["is_running"]
        or maintenance_state["is_running"]
        or segmentation_state["is_running"]
    ):
        raise HTTPException(status_code=409, detail="已有训练或维护任务正在运行。")
    require_trained_model()
    maintenance_state.update({
        "is_running": True, "status": "queued", "message": "多原型任务排队中..."
    })
    background_tasks.add_task(background_prototype_rebuild, req)
    return {"message": "多原型重建任务已启动。"}


@app.post("/api/maintenance/import-model-package")
async def import_model_package(
        file: UploadFile = File(...),
        package_sha256: str = Form(...),
        import_token: str = Form(...),
):
    """Import a user-selected model and merge prototypes without replacing images."""
    global model_weights_loaded
    if (
        training_state["is_training"]
        or appearance_state["is_training"]
        or ssl_state["is_running"]
        or maintenance_state["is_running"]
        or segmentation_state["is_running"]
    ):
        raise HTTPException(status_code=409, detail="已有训练、维护或重分割任务正在运行。")
    if not secrets.compare_digest(import_token, MODEL_IMPORT_TOKEN):
        raise HTTPException(status_code=403, detail="模型导入会话令牌无效，请刷新页面后重试。")
    if not file.filename or not file.filename.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="只接受 Haworthia OMICS 模型包 ZIP。")

    payload = bytearray()
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        payload.extend(chunk)
        if len(payload) > MAX_PACKAGE_BYTES:
            raise HTTPException(status_code=413, detail="模型包超过 128 MB 安全上限。")

    try:
        inspected = inspect_model_package(bytes(payload), package_sha256)
        state = _validate_model_state(inspected.model_bytes)
    except ModelPackageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not gpu_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="计算引擎正忙，请稍后重试。")

    backup_dir = Path("backups") / (
        "model_import_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    database_backup = backup_dir / Path(DB_PATH).name
    model_path = Path(MODEL_PATH).expanduser()
    checkpoint_path = Path(CHKPT_BASE_PATH).expanduser()
    model_backup = backup_dir / model_path.name
    checkpoint_backup = backup_dir / checkpoint_path.name
    original_model_exists = model_path.exists()
    original_checkpoint_exists = checkpoint_path.exists()
    original_loaded = model_weights_loaded
    original_state = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }
    database_changed = False
    model_file_changed = False
    checkpoint_archived = False

    try:
        maintenance_state.update({
            "is_running": True,
            "status": "running",
            "message": "正在校验并导入模型包...",
        })
        backup_dir.mkdir(parents=True, exist_ok=False)
        _backup_database(DB_PATH, database_backup)
        if original_model_exists:
            shutil.copy2(model_path, model_backup)
        if original_checkpoint_exists:
            shutil.copy2(checkpoint_path, checkpoint_backup)
        (backup_dir / "PACKAGE_SHA256.txt").write_text(
            inspected.package_sha256 + "\n", encoding="ascii"
        )

        merged = merge_catalog(inspected.catalog_bytes, DB_PATH)
        database_changed = True
        write_bytes_atomic(model_path, inspected.model_bytes)
        model_file_changed = True
        if original_checkpoint_exists:
            checkpoint_path.unlink()
            checkpoint_archived = True

        model.load_state_dict(state, strict=True)
        model.to(DEVICE)
        model.eval()
        model_weights_loaded = True
        maintenance_state.update({
            "is_running": False,
            "status": "completed",
            "message": "模型包导入完成。",
        })
        return {
            "message": "模型、类群标签和数值原型已导入；本地图片与额外类群已保留。",
            "package_sha256": inspected.package_sha256,
            "model_version": inspected.manifest.get("model_version", "unknown"),
            "catalog": merged,
            "backup_path": str(backup_dir.resolve()),
            "checkpoint_archived": original_checkpoint_exists,
        }
    except Exception as exc:
        restore_failed = False
        try:
            if database_changed and database_backup.exists():
                _restore_database(database_backup, DB_PATH)
            if model_file_changed:
                if original_model_exists and model_backup.exists():
                    shutil.copy2(model_backup, model_path)
                elif model_path.exists():
                    model_path.unlink()
            if checkpoint_archived and checkpoint_backup.exists():
                shutil.copy2(checkpoint_backup, checkpoint_path)
            model.load_state_dict(original_state, strict=True)
            model.to(DEVICE)
            model.eval()
            model_weights_loaded = original_loaded
        except Exception:
            restore_failed = True
        finally:
            maintenance_state.update({
                "is_running": False,
                "status": "failed",
                "message": (
                    "模型包导入失败，自动恢复也未完整完成；请使用导入前备份。"
                    if restore_failed
                    else "模型包导入失败，已恢复导入前状态。"
                ),
            })
        raise HTTPException(
            status_code=500,
            detail=(
                f"模型包导入失败，自动恢复未完整完成；请从 {backup_dir.resolve()} 恢复。"
                if restore_failed
                else "模型包导入失败，程序已恢复导入前的数据库和模型。"
            ),
        ) from exc
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gpu_lock.release()


@app.post("/api/maintenance/export-model-package")
def export_model_package(export_token: str = Form(...)):
    """Export the current user model and numeric prototypes without any images."""
    if not secrets.compare_digest(export_token, MODEL_IMPORT_TOKEN):
        raise HTTPException(status_code=403, detail="模型导出会话令牌无效，请刷新页面后重试。")
    if (
        training_state["is_training"]
        or appearance_state["is_training"]
        or ssl_state["is_running"]
        or maintenance_state["is_running"]
        or segmentation_state["is_running"]
    ):
        raise HTTPException(status_code=409, detail="已有训练、维护或重分割任务正在运行。")
    require_trained_model()
    if get_database_overview().get("prototype_count", 0) == 0:
        raise HTTPException(status_code=409, detail="当前没有数值原型，请先完成训练或原型重建。")
    if not gpu_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="计算引擎正忙，请稍后重试。")
    try:
        maintenance_state.update({
            "is_running": True,
            "status": "running",
            "message": "正在生成不含图片的模型包...",
        })
        model_path = Path(MODEL_PATH).expanduser()
        if not model_path.is_file():
            raise ModelPackageError("当前模型文件不存在，无法导出。")
        _validate_model_state(model_path.read_bytes())
        exported = build_model_package(model_path, DB_PATH)
        maintenance_state.update({
            "is_running": False,
            "status": "completed",
            "message": "模型包导出完成。",
        })
        return Response(
            content=exported.payload,
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="{exported.filename}"',
                "X-Package-Filename": exported.filename,
                "X-Package-SHA256": exported.package_sha256,
                "X-Model-SHA256": exported.model_sha256,
            },
        )
    except ModelPackageError as exc:
        maintenance_state.update({
            "is_running": False,
            "status": "failed",
            "message": str(exc),
        })
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        maintenance_state.update({
            "is_running": False,
            "status": "failed",
            "message": "模型包导出失败。",
        })
        raise HTTPException(status_code=500, detail="模型包导出失败。") from exc
    finally:
        gpu_lock.release()


@app.get("/api/maintenance/status")
def get_maintenance_status():
    return maintenance_state


@app.get("/api/maintenance/attention-diagnostics")
def attention_diagnostics(sample_limit: int = 128):
    if (
        training_state["is_training"]
        or appearance_state["is_training"]
        or ssl_state["is_running"]
        or maintenance_state["is_running"]
        or segmentation_state["is_running"]
    ):
        raise HTTPException(status_code=409, detail="GPU 正在执行其他任务。")
    require_trained_model()
    if not gpu_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="GPU 已被锁定。")
    try:
        return diagnose_attention(model, DEVICE, min(max(sample_limit, 16), 512))
    finally:
        gpu_lock.release()


@app.post("/api/maintenance/snapshot")
def create_snapshot(req: SnapshotRequest):
    if (
        training_state["is_training"]
        or appearance_state["is_training"]
        or ssl_state["is_running"]
        or maintenance_state["is_running"]
        or segmentation_state["is_running"]
    ):
        raise HTTPException(status_code=409, detail="请等待训练或维护任务结束后再创建快照。")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = Path("backups") / timestamp
    target.mkdir(parents=True, exist_ok=False)

    source_db = sqlite3.connect(DB_PATH)
    backup_db = sqlite3.connect(target / Path(DB_PATH).name)
    try:
        source_db.backup(backup_db)
    finally:
        backup_db.close()
        source_db.close()

    copied_files = [Path(DB_PATH).name]
    for asset in (
        MODEL_PATH,
        CHKPT_BASE_PATH,
        APPEARANCE_MODEL_PATH,
        APPEARANCE_CHECKPOINT_PATH,
    ):
        source = Path(asset)
        if source.exists():
            shutil.copy2(source, target / source.name)
            copied_files.append(source.name)

    if req.include_images:
        shutil.copytree(IMG_DIR, target / IMG_DIR)
        copied_files.append(IMG_DIR)

    return {
        "message": "完整快照创建成功。" if req.include_images else "模型与数据库快照创建成功。",
        "path": str(target.resolve()),
        "contents": copied_files,
    }
