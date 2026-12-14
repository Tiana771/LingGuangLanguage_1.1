from __future__ import annotations

import gc
import importlib
import os
import sys
import tempfile
import threading
import time
import types
import zipfile
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CODE_ZIP = Path(r"E:\unisignCode\Uni-Sign-main.zip")
DEFAULT_CHECKPOINT = Path(r"E:\signLanguage\wight\csl_daily_pose_only_slt.pth")
DEFAULT_MT5_DIR = Path(r"E:\mt5-base")
MAX_MODEL_FRAMES = 256


def configured_paths() -> tuple[Path, Path, Path]:
    code_zip = Path(os.environ.get("UNISIGN_CODE_ZIP", str(DEFAULT_CODE_ZIP))).expanduser()
    checkpoint = Path(os.environ.get("UNISIGN_CHECKPOINT", str(DEFAULT_CHECKPOINT))).expanduser()
    mt5_dir = Path(os.environ.get("UNISIGN_MT5_DIR", str(DEFAULT_MT5_DIR))).expanduser()
    return code_zip, checkpoint, mt5_dir


def inspect_configuration() -> dict[str, Any]:
    code_zip, checkpoint, mt5_dir = configured_paths()
    missing = []
    if not code_zip.is_file():
        missing.append("Uni-Sign 代码压缩包")
    if not checkpoint.is_file():
        missing.append("CSL-Daily pose-only 权重")
    if not (mt5_dir / "config.json").is_file():
        missing.append("mT5-base 模型目录")
    return {
        "ready": not missing,
        "missing": missing,
        "device": "CPU",
        "code_zip": str(code_zip),
        "checkpoint": str(checkpoint),
        "mt5_dir": str(mt5_dir),
    }


def _safe_extract_code(code_zip: Path, destination: Path) -> Path:
    root = destination / "Uni-Sign-main"
    if (root / "models.py").is_file():
        _patch_local_cpu_compatibility(root)
        return root
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(code_zip) as archive:
        for member in archive.infolist():
            relative = Path(member.filename)
            if relative.is_absolute() or ".." in relative.parts:
                continue
            if not relative.parts or relative.parts[0] != "Uni-Sign-main":
                continue
            archive.extract(member, destination)

    if not (root / "models.py").is_file():
        raise RuntimeError("Uni-Sign 压缩包内没有找到 models.py")
    _patch_local_cpu_compatibility(root)
    return root


def _patch_local_cpu_compatibility(code_root: Path) -> None:
    model_file = code_root / "models.py"
    source = model_file.read_text(encoding="utf-8")
    source = source.replace(
        "T5Tokenizer.from_pretrained(mt5_path, legacy=False)",
        "T5Tokenizer.from_pretrained(mt5_path, legacy=True)",
    )
    source = source.replace(
        "from transformers import MT5ForConditionalGeneration, T5Tokenizer",
        "from transformers import MT5Config, MT5ForConditionalGeneration, T5Tokenizer",
    )
    source = source.replace(
        "self.mt5_model = MT5ForConditionalGeneration.from_pretrained(mt5_path)",
        "self.mt5_model = MT5ForConditionalGeneration(MT5Config.from_pretrained(mt5_path))",
    )
    source = source.replace(
        "self.mt5_model = MT5ForConditionalGeneration.from_config(MT5Config.from_pretrained(mt5_path))",
        "self.mt5_model = MT5ForConditionalGeneration(MT5Config.from_pretrained(mt5_path))",
    )
    model_file.write_text(source, encoding="utf-8")


def _install_optional_import_shims() -> None:
    utils_shim = types.ModuleType("utils")
    sys.modules.setdefault("utils", utils_shim)
    decord_shim = types.ModuleType("decord")
    decord_shim.__spec__ = object()
    decord_shim.VideoReader = None
    decord_shim.cpu = None
    sys.modules.setdefault("decord", decord_shim)


def _load_runtime_modules(code_root: Path, mt5_dir: Path):
    rtmlib_root = code_root / "demo" / "rtmlib-main"
    sys.path.insert(0, str(rtmlib_root))
    sys.path.insert(0, str(code_root))
    os.chdir(code_root)
    importlib.invalidate_caches()

    _install_optional_import_shims()
    config = importlib.import_module("config")
    config.mt5_path = str(mt5_dir)

    models = importlib.import_module("models")
    datasets = importlib.import_module("datasets")
    from rtmlib import Wholebody

    return models, datasets, Wholebody


class UniSignRuntime:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False
        self._model = None
        self._dataset_type = None
        self._pose_estimator = None
        self._torch = None
        self._cv2 = None
        self._np = None
        self._checkpoint_path = None

    def _load(self) -> None:
        if self._loaded:
            return
        config_state = inspect_configuration()
        if not config_state["ready"]:
            raise RuntimeError("模型文件不齐全：" + "、".join(config_state["missing"]))

        import torch
        import cv2
        import numpy as np

        torch.set_num_threads(min(6, os.cpu_count() or 2))
        try:
            torch.set_num_interop_threads(2)
        except RuntimeError:
            pass

        code_zip, checkpoint_path, mt5_dir = configured_paths()
        temp_root = Path(tempfile.gettempdir()) / "linguang-unisign-probe"
        code_root = _safe_extract_code(code_zip, temp_root)

        models, datasets, Wholebody = _load_runtime_modules(code_root, mt5_dir)
        args = types.SimpleNamespace(
            hidden_dim=256,
            dataset="CSL_Daily",
            rgb_support=False,
            label_smoothing=0.0,
            max_length=MAX_MODEL_FRAMES,
            task="SLT",
        )

        print("[probe] loading CSL-Daily model on CPU")
        model = models.Uni_Sign(args)
        checkpoint = torch.load(str(checkpoint_path), map_location="cpu", mmap=True, weights_only=False)
        state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        model.load_state_dict(state_dict, strict=True)
        del state_dict, checkpoint
        gc.collect()
        model.eval()
        model.to(torch.float32)

        pose_estimator = Wholebody(
            to_openpose=False,
            mode="lightweight",
            backend="onnxruntime",
            device="cpu",
        )
        self._torch = torch
        self._cv2 = cv2
        self._np = np
        self._model = model
        self._dataset_type = datasets.S2T_Dataset_online
        self._pose_estimator = pose_estimator
        self._checkpoint_path = checkpoint_path
        self._loaded = True

    def _read_frames(self, video_path: Path):
        cv2 = self._cv2
        np = self._np
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError("无法读取录制的视频。请重新录制一段较短的视频。")

        frames = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
        capture.release()

        if not frames:
            raise RuntimeError("视频中没有可用帧。请重新录制。")
        if len(frames) > MAX_MODEL_FRAMES:
            selected = np.linspace(0, len(frames) - 1, MAX_MODEL_FRAMES).astype(np.int64)
            frames = [frames[int(frame_index)] for frame_index in selected]
        return frames

    def _extract_pose(self, frames):
        np = self._np
        pose_data = {"keypoints": [], "scores": []}
        for frame in frames:
            keypoints, scores = self._pose_estimator(np.uint8(frame))
            height, width = frame.shape[:2]
            if keypoints is None or len(keypoints) == 0:
                normalized = np.zeros((1, 133, 2), dtype=np.float32)
                confidence = np.zeros((1, 133), dtype=np.float32)
            else:
                person_scores = np.asarray(scores)
                person_index = int(np.argmax(person_scores.mean(axis=-1))) if len(keypoints) > 1 else 0
                normalized = np.asarray(keypoints[person_index:person_index + 1], dtype=np.float32)
                confidence = np.asarray(scores[person_index:person_index + 1], dtype=np.float32)
                normalized = normalized / np.asarray([width, height], dtype=np.float32)[None, None, :]
            pose_data["keypoints"].append(normalized)
            pose_data["scores"].append(confidence)
        return pose_data

    def _pose_coverage(self, pose_data) -> dict[str, int]:
        np = self._np
        scores = np.concatenate(pose_data["scores"], axis=0)
        body_indices = np.asarray([0, *range(3, 11)])
        body_counts = (scores[:, body_indices] >= 0.3).sum(axis=1)
        left_hand_counts = (scores[:, 91:112] >= 0.3).sum(axis=1)
        right_hand_counts = (scores[:, 112:133] >= 0.3).sum(axis=1)
        left_visible = left_hand_counts >= 8
        right_visible = right_hand_counts >= 8

        return {
            "body_visible_frames": int((body_counts >= 5).sum()),
            "hand_visible_frames": int((left_visible | right_visible).sum()),
            "both_hands_visible_frames": int((left_visible & right_visible).sum()),
        }

    def _translate_pose(self, pose_data) -> str:
        torch = self._torch
        online_dataset = self._dataset_type(
            types.SimpleNamespace(rgb_support=False, max_length=MAX_MODEL_FRAMES)
        )
        online_dataset.pose_data = pose_data
        src_input, tgt_input = online_dataset.collate_fn([online_dataset[0]])
        for key, value in src_input.items():
            if torch.is_tensor(value) and value.is_floating_point():
                src_input[key] = value.to(dtype=torch.float32)

        with torch.inference_mode():
            encoded = self._model(src_input, tgt_input)
            output = self._model.generate(encoded, max_new_tokens=100, num_beams=4)
        return self._model.mt5_tokenizer.batch_decode(output, skip_special_tokens=True)[0].strip()

    def translate(self, video_path: Path) -> dict[str, Any]:
        with self._lock:
            load_started = time.perf_counter()
            self._load()
            load_ms = int((time.perf_counter() - load_started) * 1000)

            frames = self._read_frames(video_path)
            pose_started = time.perf_counter()
            pose_data = self._extract_pose(frames)
            coverage = self._pose_coverage(pose_data)
            pose_ms = int((time.perf_counter() - pose_started) * 1000)

            model_started = time.perf_counter()
            translation = self._translate_pose(pose_data)
            model_ms = int((time.perf_counter() - model_started) * 1000)

            return {
                "translation": translation,
                "frame_count": len(frames),
                **coverage,
                "pose_ms": pose_ms,
                "model_ms": model_ms,
                "load_ms": load_ms,
                "device": "CPU",
            }


_runtime: UniSignRuntime | None = None
_runtime_lock = threading.Lock()


def get_runtime() -> UniSignRuntime:
    global _runtime
    if _runtime is None:
        with _runtime_lock:
            if _runtime is None:
                _runtime = UniSignRuntime()
    return _runtime










