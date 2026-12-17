"""Flask Web UI for the TensorFlow image classification / TFLite workflow.

Run:
    python web/app.py            # http://localhost:7860
    python web/app.py --port 8000 --host 127.0.0.1

The training / export / evaluation logic reuses ``modules/`` and ``lib/`` so the
Web UI stays in sync with the CLI pipeline.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import io
import os
import platform
import random
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_file, send_from_directory

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tensorflow as tf  # noqa: E402
from lib import AU, polt_improved  # noqa: E402,F401
from modules import export_utils, model_utils, plot_utils  # noqa: E402

APP = Flask(__name__, template_folder="templates", static_folder="static")
try:
    APP.json.ensure_ascii = False
except AttributeError:
    pass

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EXCLUDE_DIRS = {
    "train", "val", "test", "cache", "model", "build", "dist",
    "modules", "qt", "lib", "web", ".git", ".github", "processed_dataset",
    "__pycache__", "assets",
}

ALPHA_OPTIONS = {
    "MobileNetV1": [0.25, 0.5, 0.75, 1.0],
    "MobileNetV2": [0.35, 0.5, 0.75, 1.0, 1.3, 1.4],
}

DEFAULT_PARAMS = {
    "base_dir": "",
    "model_type": "MobileNetV2",
    "alpha": 0.35,
    "img_size": 160,
    "batch_size": 16,
    "learning_rate": 0.00015,
    "learning_rate2": 0.000015,
    "patience": 3,
    "patience2": 3,
    "dropout_rate": 0.8,
    "epochs_stage1": 10,
    "epochs_stage2": 10,
    "run_stage2": False,
    "split_ratio": [0.75, 0.2, 0.05],
}


def _device_summary():
    try:
        gpus = tf.config.list_physical_devices("GPU")
    except Exception:
        gpus = []
    if gpus:
        try:
            details = tf.config.experimental.get_device_details(gpus[0])
            name = details.get("device_name") or "GPU"
        except Exception:
            name = "GPU"
        return f"加速设备: {name} · TensorFlow {tf.__version__}"
    return f"运行设备: CPU · TensorFlow {tf.__version__}"


def _initial_state():
    return {
        "device": _device_summary(),
        "defaults": copy.deepcopy(DEFAULT_PARAMS),
        "dataset": {"preview_v": 0, "preview_labels": []},
        "training": {
            "running": False,
            "done": False,
            "error": None,
            "status": "准备就绪",
            "progress": 0,
            "logs": [],
            "log_v": 0,
            "export_dir": None,
            "best_val_acc": None,
            "curve_v": 0,
            "cm_v": 0,
        },
        "export": {
            "running": False,
            "done": False,
            "error": None,
            "progress": 0,
            "info": "等待训练完成...",
            "model_path": "",
            "size_kb": None,
            "v": 0,
        },
        "test": {
            "running": False,
            "done": False,
            "error": None,
            "progress": 0,
            "status": "等待运行",
            "logs": [],
            "log_v": 0,
            "overall": None,
            "chart_path": "",
            "chart_v": 0,
        },
    }


STATE_LOCK = threading.RLock()
STATE = _initial_state()
RUNTIME = {
    "model": None,
    "validation_raw": None,
    "class_names": [],
    "working_dir": "",
    "export_dir": None,
    "preview_paths": [],
    "params": {},
}


# --------------------------------------------------------------------------- helpers

def resolve_path(raw_path):
    path = os.path.expanduser((raw_path or "").strip())
    if not path:
        return ""
    if not os.path.isabs(path):
        path = str(PROJECT_ROOT / path)
    return os.path.abspath(path)


def _list_class_dirs(directory):
    try:
        return sorted(
            name for name in os.listdir(directory)
            if os.path.isdir(os.path.join(directory, name)) and name not in EXCLUDE_DIRS
        )
    except OSError:
        return []


def _count_images(directory):
    count = 0
    try:
        for entry in os.scandir(directory):
            if entry.is_file() and os.path.splitext(entry.name)[1].lower() in IMAGE_EXTS:
                count += 1
    except OSError:
        pass
    return count


def inspect_dataset(base_dir):
    info = {
        "mode": "none",
        "source": "",
        "categories": [],
        "status": "尚未选择有效的数据集目录",
        "level": "info",
        "split_applicable": False,
        "train_count": 0,
        "val_count": 0,
        "test_count": 0,
        "_preview_root": "",
    }
    if not base_dir or not os.path.isdir(base_dir):
        return info

    train_dir = os.path.join(base_dir, "train")
    val_dir = os.path.join(base_dir, "val")
    has_train = os.path.isdir(train_dir)
    has_val = os.path.isdir(val_dir)

    if has_train and has_val:
        cats = _list_class_dirs(train_dir)
        info.update(mode="existing", source=base_dir, categories=cats, split_applicable=False,
                    _preview_root=train_dir)
        info["train_count"] = sum(_count_images(os.path.join(train_dir, c)) for c in cats)
        val_cats = set(_list_class_dirs(val_dir))
        info["val_count"] = sum(_count_images(os.path.join(val_dir, c)) for c in cats if c in val_cats)
        test_dir = os.path.join(base_dir, "test")
        if os.path.isdir(test_dir):
            test_cats = set(_list_class_dirs(test_dir))
            info["test_count"] = sum(_count_images(os.path.join(test_dir, c)) for c in cats if c in test_cats)
        if not cats:
            info.update(mode="invalid", level="error",
                        status="train 目录下没有找到类别文件夹，请检查数据集结构。")
        else:
            extra = f" · 测试 {info['test_count']} 张" if info["test_count"] else ""
            info["status"] = (
                f"已检测到 train / val 结构 · {len(cats)} 个类别 · "
                f"训练 {info['train_count']} 张 · 验证 {info['val_count']} 张{extra}"
            )
            info["level"] = "ok"
        return info

    if has_train != has_val:
        missing = "val" if has_train else "train"
        info.update(mode="invalid", level="error",
                    status=f"只检测到 train/val 之一，缺少 {missing} 目录，请补全或调整数据集结构。")
        return info

    processed_dir = os.path.join(base_dir, "processed_dataset")
    p_train = os.path.join(processed_dir, "train")
    p_val = os.path.join(processed_dir, "val")
    if os.path.isdir(p_train) and os.path.isdir(p_val):
        cats = _list_class_dirs(p_train)
        info.update(mode="processed", source=processed_dir, categories=cats,
                    split_applicable=False, _preview_root=p_train)
        info["train_count"] = sum(_count_images(os.path.join(p_train, c)) for c in cats)
        val_cats = set(_list_class_dirs(p_val))
        info["val_count"] = sum(_count_images(os.path.join(p_val, c)) for c in cats if c in val_cats)
        p_test = os.path.join(processed_dir, "test")
        if os.path.isdir(p_test):
            test_cats = set(_list_class_dirs(p_test))
            info["test_count"] = sum(_count_images(os.path.join(p_test, c)) for c in cats if c in test_cats)
        if not cats:
            info.update(mode="invalid", level="error",
                        status="processed_dataset/train 下没有找到类别文件夹。")
        else:
            extra = f" · 测试 {info['test_count']} 张" if info["test_count"] else ""
            info["status"] = (
                f"已检测到 processed_dataset · {len(cats)} 个类别 · "
                f"训练 {info['train_count']} 张 · 验证 {info['val_count']} 张{extra}"
            )
            info["level"] = "ok"
        return info

    cats = _list_class_dirs(base_dir)
    info.update(mode="auto", source=base_dir, categories=cats, split_applicable=True,
                _preview_root=base_dir)
    total = sum(_count_images(os.path.join(base_dir, c)) for c in cats)
    info["train_count"] = total
    if not cats:
        info.update(mode="invalid", level="error",
                    status="未找到类别文件夹：请选择包含 train/val 的目录，或直接包含类别子文件夹的目录。")
    else:
        info["status"] = (
            f"未检测到 train/val，将按下方比例自动划分 · {len(cats)} 个类别 · 共 {total} 张图片"
        )
        info["level"] = "ok"
    return info


def _sample_preview(root, categories, limit=8):
    all_imgs = []
    for category in categories:
        cat_dir = os.path.join(root, category)
        try:
            for entry in os.scandir(cat_dir):
                if entry.is_file() and os.path.splitext(entry.name)[1].lower() in IMAGE_EXTS:
                    all_imgs.append((entry.path, category))
        except OSError:
            continue
    if not all_imgs:
        return [], []
    chosen = random.sample(all_imgs, min(len(all_imgs), limit))
    return [path for path, _ in chosen], [cat for _, cat in chosen]


def _validate_train_payload(data):
    if not isinstance(data, dict):
        raise ValueError("请求参数无效")
    base_dir = resolve_path(data.get("base_dir", ""))
    if not base_dir or not os.path.isdir(base_dir):
        raise ValueError("请选择有效的数据集目录")
    info = inspect_dataset(base_dir)
    if info["mode"] in ("none", "invalid") or not info["categories"]:
        raise ValueError(info["status"])

    model_type = str(data.get("model_type", "MobileNetV2"))
    if model_type not in ALPHA_OPTIONS:
        raise ValueError("不支持的模型类型")
    try:
        alpha = float(data.get("alpha", 0.35))
    except (TypeError, ValueError):
        raise ValueError("无效的宽度系数")
    if not any(abs(alpha - opt) < 1e-6 for opt in ALPHA_OPTIONS[model_type]):
        raise ValueError(f"{model_type} 不支持该宽度系数 alpha={alpha}")

    def int_field(name, label, low, high):
        try:
            value = int(data.get(name))
        except (TypeError, ValueError):
            raise ValueError(f"{label} 不是有效整数")
        if not (low <= value <= high):
            raise ValueError(f"{label} 取值范围为 {low} - {high}")
        return value

    def float_field(name, label, low=None, high=None):
        try:
            value = float(data.get(name))
        except (TypeError, ValueError):
            raise ValueError(f"{label} 不是有效数字")
        if low is not None and value < low:
            raise ValueError(f"{label} 不能小于 {low}")
        if high is not None and value > high:
            raise ValueError(f"{label} 不能大于 {high}")
        return value

    img_size = int_field("img_size", "输入尺寸", 32, 512)
    batch_size = int_field("batch_size", "Batch Size", 1, 512)
    learning_rate = float_field("learning_rate", "第一阶段学习率", low=1e-12)
    learning_rate2 = float_field("learning_rate2", "第二阶段学习率", low=1e-12)
    patience = int_field("patience", "第一阶段早停", 0, 1000)
    patience2 = int_field("patience2", "第二阶段早停", 0, 1000)
    dropout_rate = float_field("dropout_rate", "Dropout 率", 0.0, 1.0)
    epochs_stage1 = int_field("epochs_stage1", "第一阶段 Epochs", 1, 1000)
    epochs_stage2 = int_field("epochs_stage2", "第二阶段 Epochs", 1, 1000)
    run_stage2 = bool(data.get("run_stage2", False))

    ratio = data.get("split_ratio", [0.75, 0.2, 0.05])
    if not isinstance(ratio, (list, tuple)) or len(ratio) != 3:
        raise ValueError("划分比例格式无效")
    try:
        ratio = [float(x) for x in ratio]
    except (TypeError, ValueError):
        raise ValueError("划分比例必须为数字")
    if any(x < 0 or x > 1 for x in ratio) or abs(sum(ratio) - 1.0) > 1e-4:
        raise ValueError("训练集、验证集、测试集比例总和必须为 1.0")

    return {
        "base_dir": base_dir,
        "model_type": model_type,
        "alpha": alpha,
        "img_size": img_size,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "learning_rate2": learning_rate2,
        "patience": patience,
        "patience2": patience2,
        "dropout_rate": dropout_rate,
        "epochs_stage1": epochs_stage1,
        "epochs_stage2": epochs_stage2,
        "run_stage2": run_stage2,
        "split_ratio": ratio,
    }


def _log_train(text):
    with STATE_LOCK:
        logs = STATE["training"]["logs"]
        logs.append(text)
        if len(logs) > 1000:
            STATE["training"]["logs"] = logs[-1000:]
        STATE["training"]["log_v"] += 1


def _set_train_status(text):
    with STATE_LOCK:
        STATE["training"]["status"] = text


def _set_train_progress(value):
    value = max(0, min(100, int(value)))
    with STATE_LOCK:
        STATE["training"]["progress"] = value


def _set_export_progress(value):
    value = max(0, min(100, int(value)))
    with STATE_LOCK:
        STATE["export"]["progress"] = value


def _set_test_progress(value):
    value = max(0, min(100, int(value)))
    with STATE_LOCK:
        STATE["test"]["progress"] = value


class _HistoryBuffer:
    def __init__(self):
        self.history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}


class WebLogCallback(tf.keras.callbacks.Callback):
    """Streams progress/logs/curves from a training thread into Flask state."""

    def __init__(self, stage_name, epochs, start_pct, end_pct, save_dir, histories):
        super().__init__()
        self.stage_name = stage_name
        self.epochs = max(int(epochs), 1)
        self.start_pct = float(start_pct)
        self.end_pct = float(end_pct)
        self.save_dir = save_dir
        self.histories = histories
        self.current_epoch = 0
        self.current_history = _HistoryBuffer()
        self.histories.append(self.current_history)

    def _overall_pct(self, frac):
        frac = max(0.0, min(1.0, frac))
        return int(round(self.start_pct + frac * (self.end_pct - self.start_pct)))

    def on_epoch_begin(self, epoch, logs=None):
        self.current_epoch = epoch
        _set_train_status(f"{self.stage_name} 训练中 · Epoch {epoch + 1}/{self.epochs}")

    def on_batch_end(self, batch, logs=None):
        steps = self.params.get("steps", 1) if self.params else 1
        steps = max(int(steps or 1), 1)
        frac = (self.current_epoch + (batch + 1) / steps) / self.epochs
        _set_train_progress(self._overall_pct(frac))

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        for key in ("loss", "accuracy", "val_loss", "val_accuracy"):
            if key in logs:
                self.current_history.history[key].append(logs[key])
        parts = []
        for key, label in (("loss", "loss"), ("accuracy", "acc"),
                           ("val_loss", "val_loss"), ("val_accuracy", "val_acc")):
            if key in logs:
                if key.endswith("accuracy"):
                    parts.append(f"{label} {logs[key] * 100:.2f}%")
                else:
                    parts.append(f"{label} {logs[key]:.4f}")
        _log_train(f"[{self.stage_name}] Epoch {epoch + 1}/{self.epochs} · " + " · ".join(parts))
        _set_train_progress(self._overall_pct((epoch + 1) / self.epochs))
        try:
            import matplotlib.pyplot as plt
            plt.close("all")
            polt_improved.plot_combined_curves_improved(self.histories, save_dir=self.save_dir)
            with STATE_LOCK:
                STATE["training"]["curve_v"] += 1
        except Exception as exc:
            _log_train(f"[警告] 实时曲线绘制失败: {exc}")


# --------------------------------------------------------------------------- training worker

def _run_training(params):
    try:
        p = params
        with STATE_LOCK:
            RUNTIME["params"] = p
        _log_train("=" * 50)
        _log_train("开始初始化训练环境...")

        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            _log_train(f"训练设备: GPU (检测到 {len(gpus)} 个)")
            try:
                cmd = (
                    "nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version "
                    "--format=csv,noheader,nounits"
                )
                result = subprocess.check_output(cmd, shell=True).decode().strip().split("\n")
                for i, line in enumerate(result):
                    parts = [part.strip() for part in line.split(",")]
                    if len(parts) == 4:
                        name, mem, cap, driver = parts
                        _log_train(f" -> GPU {i}: {name}")
                        _log_train(f"    显存总量: {mem} MB · 算力: {cap} · 驱动: {driver}")
            except Exception:
                _log_train(f"设备: {[gpu.name for gpu in gpus]}")
        else:
            _log_train("训练设备: CPU (未检测到兼容的 NVIDIA GPU)")
        _log_train(f"TensorFlow: {tf.__version__} · Python: {platform.python_version()}")
        _log_train("-" * 30)

        _set_train_status("正在加载并预热数据集...")
        shutil.rmtree(str(model_utils.CACHE_DIR), ignore_errors=True)
        _log_train("加载数据中（正在预热缓存，请耐心等待）...")
        img_size = (p["img_size"], p["img_size"])
        train_ds, val_ds, validation_raw, class_names, working_dir = model_utils.prepare_datasets(
            p["base_dir"],
            img_size=img_size,
            batch_size=p["batch_size"],
            split_ratio=tuple(p["split_ratio"]),
            augment=False,
            cache_tag="stage1",
        )
        model = model_utils.build_model(
            len(class_names),
            model_type=p["model_type"],
            alpha=p["alpha"],
            img_size=img_size,
            dropout_rate=p["dropout_rate"],
        )
        _log_train(f"数据就绪: {len(class_names)} 个类别 ({', '.join(class_names)})")

        export_dir = Path(PROJECT_ROOT) / "model" / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        os.makedirs(export_dir, exist_ok=True)
        export_dir_str = str(export_dir)
        with STATE_LOCK:
            RUNTIME.update(
                model=model,
                validation_raw=validation_raw,
                class_names=class_names,
                working_dir=working_dir,
                export_dir=export_dir_str,
            )
            STATE["training"]["export_dir"] = export_dir_str
        _log_train(f"输出目录: {export_dir_str}")

        epochs1 = p["epochs_stage1"]
        epochs2 = p["epochs_stage2"] if p["run_stage2"] else 0
        total_epochs = max(epochs1 + epochs2, 1)
        stage1_share = (epochs1 / total_epochs * 100.0) if p["run_stage2"] else 100.0

        _set_train_status("阶段 1 训练中...")
        _log_train(f"Phase 1: 开始训练 (epochs={epochs1})...")
        _set_train_progress(0)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(p["learning_rate"]),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        cb1 = WebLogCallback("阶段 1", epochs1, 0.0, stage1_share, export_dir_str, [])
        es1 = tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=p["patience"], restore_best_weights=True
        )
        h1 = model.fit(
            train_ds, validation_data=val_ds, epochs=epochs1, callbacks=[cb1, es1], verbose=0
        )
        stage1_path = os.path.join(export_dir_str, "stage1_model.h5")
        model.save(stage1_path)
        _log_train(f"阶段 1 模型已保存: {stage1_path}")
        histories = [h1]

        if p["run_stage2"]:
            _set_train_progress(int(round(stage1_share)))
            _set_train_status("阶段 2 微调中...")
            _log_train(f"Phase 2: 使用数据增强微调 (epochs={epochs2})...")
            train_ds2, _, _, _, _ = model_utils.prepare_datasets(
                p["base_dir"],
                img_size=img_size,
                batch_size=p["batch_size"],
                split_ratio=tuple(p["split_ratio"]),
                augment=True,
                cache_tag="stage2",
            )
            model.trainable = True
            model.compile(
                optimizer=tf.keras.optimizers.Adam(p["learning_rate2"]),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )
            cb2 = WebLogCallback(
                "阶段 2", epochs2, stage1_share, 100.0, export_dir_str, histories
            )
            es2 = tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy", patience=p["patience2"], restore_best_weights=True
            )
            h2 = model.fit(
                train_ds2, validation_data=val_ds, epochs=epochs2, callbacks=[cb2, es2], verbose=0
            )
            histories.append(h2)
            stage2_path = os.path.join(export_dir_str, "stage2_model.h5")
            model.save(stage2_path)
            _log_train(f"阶段 2 模型已保存: {stage2_path}")

        _set_train_progress(100)
        _set_train_status("正在生成混淆矩阵...")
        cm_path = os.path.join(export_dir_str, "confusion_matrix.png")
        plot_utils.evaluate_cm(model, val_ds, class_names, save_path=cm_path)

        best = 0.0
        found = False
        for history in histories:
            values = history.history.get("val_accuracy") or []
            if values:
                best = max(best, max(values))
                found = True

        shutil.rmtree(str(model_utils.CACHE_DIR), ignore_errors=True)
        _log_train("训练完成。")
        with STATE_LOCK:
            RUNTIME.update(
                model=model,
                validation_raw=validation_raw,
                class_names=class_names,
                working_dir=working_dir,
                export_dir=export_dir_str,
            )
            STATE["training"].update(
                running=False,
                done=True,
                error=None,
                status="训练完成",
                progress=100,
                best_val_acc=(best if found else None),
                curve_v=STATE["training"]["curve_v"] + 1,
                cm_v=STATE["training"]["cm_v"] + 1,
            )
    except Exception as exc:
        _log_train(f"训练失败: {exc}")
        with STATE_LOCK:
            STATE["training"].update(running=False, done=False, error=str(exc), status="训练失败")
        try:
            shutil.rmtree(str(model_utils.CACHE_DIR), ignore_errors=True)
        except Exception:
            pass


# --------------------------------------------------------------------------- export / test workers

def _run_export(model, validation_raw, class_names, export_dir):
    try:
        out_path = export_utils.export_tflite(
            model, validation_raw, class_names, export_dir,
            progress_cb=_set_export_progress,
        )
        size_kb = os.path.getsize(out_path) / 1024.0
        _log_train(f"模型已成功导出至: {out_path}")
        with STATE_LOCK:
            STATE["export"].update(
                running=False,
                done=True,
                error=None,
                progress=100,
                model_path=out_path,
                size_kb=round(size_kb, 1),
                info=f"导出完成: model.tflite · {size_kb:.0f} KB",
                v=STATE["export"]["v"] + 1,
            )
    except Exception as exc:
        _log_train(f"导出失败: {exc}")
        with STATE_LOCK:
            STATE["export"].update(
                running=False, done=False, error=str(exc), progress=0,
                info=f"导出失败: {exc}", v=STATE["export"]["v"] + 1,
            )


def _run_test(model_path, test_dir):
    from modules import model_test_utils as model_test

    buffer = io.StringIO()
    old_stdout = sys.stdout
    try:
        sys.stdout = buffer
        try:
            chart_path, class_names, accuracies, correct, total = model_test.main(
                model_path=model_path,
                test_dir=test_dir,
                progress_cb=_set_test_progress,
            )
        finally:
            sys.stdout = old_stdout
        output = buffer.getvalue().strip()
        total_samples = int(sum(total))
        total_correct = int(sum(correct))
        overall = (total_correct / total_samples * 100.0) if total_samples else 0.0
        with STATE_LOCK:
            if output:
                STATE["test"]["logs"].append(output)
            STATE["test"].update(
                running=False,
                done=True,
                error=None,
                progress=100,
                status="评估完成",
                overall=round(overall, 2),
                chart_path=chart_path or "",
                chart_v=STATE["test"]["chart_v"] + 1,
                log_v=STATE["test"]["log_v"] + 1,
            )
    except Exception as exc:
        sys.stdout = old_stdout
        output = buffer.getvalue().strip()
        with STATE_LOCK:
            if output:
                STATE["test"]["logs"].append(output)
            STATE["test"]["logs"].append(f"评估失败: {exc}")
            STATE["test"].update(
                running=False, done=False, error=str(exc), progress=0,
                status="评估失败", log_v=STATE["test"]["log_v"] + 1,
            )


# --------------------------------------------------------------------------- routes

@APP.route("/")
def index():
    return render_template("index.html")


@APP.route("/fonts/<path:filename>")
def fonts(filename):
    return send_from_directory(str(PROJECT_ROOT / "assets" / "fonts"), filename)


@APP.route("/api/state")
def api_state():
    with STATE_LOCK:
        snapshot = copy.deepcopy(STATE)
        default_test_dir = ""
        working_dir = RUNTIME.get("working_dir") or ""
        if working_dir:
            candidate = os.path.join(working_dir, "test")
            if os.path.isdir(candidate):
                default_test_dir = candidate
        snapshot["default_test_dir"] = default_test_dir
    return jsonify(snapshot)


@APP.route("/api/dataset/inspect", methods=["POST"])
def api_dataset_inspect():
    data = request.get_json(silent=True) or {}
    base_dir = resolve_path(data.get("path", ""))
    info = inspect_dataset(base_dir)
    preview_paths, preview_labels = [], []
    if info["level"] == "ok" and info["categories"]:
        preview_paths, preview_labels = _sample_preview(info["_preview_root"], info["categories"])
    with STATE_LOCK:
        RUNTIME["preview_paths"] = preview_paths
        STATE["dataset"]["preview_v"] += 1
        STATE["dataset"]["preview_labels"] = preview_labels
        preview_v = STATE["dataset"]["preview_v"]
    response = {key: value for key, value in info.items() if not key.startswith("_")}
    response.update(path=base_dir, preview_v=preview_v, preview_count=len(preview_paths))
    return jsonify(response)


@APP.route("/api/dataset/image/<int:index>")
def api_dataset_image(index):
    with STATE_LOCK:
        paths = list(RUNTIME.get("preview_paths") or [])
    if 0 <= index < len(paths) and os.path.isfile(paths[index]):
        return send_file(paths[index])
    return ("", 404)


@APP.route("/api/models")
def api_models():
    found = []
    for base in (PROJECT_ROOT / "model", PROJECT_ROOT / "train"):
        if base.is_dir():
            for path in base.rglob("*.tflite"):
                try:
                    mtime = path.stat().st_mtime
                except OSError:
                    mtime = 0
                found.append((mtime, str(path.relative_to(PROJECT_ROOT))))
    found.sort(reverse=True)
    return jsonify([{"path": path, "mtime": mtime} for mtime, path in found[:50]])


@APP.route("/api/train/start", methods=["POST"])
def api_train_start():
    data = request.get_json(silent=True) or {}
    try:
        params = _validate_train_payload(data)
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    with STATE_LOCK:
        if STATE["training"]["running"]:
            return jsonify({"ok": False, "error": "训练正在进行中"}), 409
        training = STATE["training"]
        training.update(
            running=True, done=False, error=None, status="正在初始化训练环境...",
            progress=0, logs=[], best_val_acc=None, export_dir=None,
        )
        training["log_v"] += 1
        training["curve_v"] += 1
        training["cm_v"] += 1
        export = STATE["export"]
        export.update(
            running=False, done=False, error=None, progress=0,
            info="等待训练完成...", model_path="", size_kb=None,
            v=export["v"] + 1,
        )
        test_state = STATE["test"]
        test_state.update(
            running=False, done=False, error=None, progress=0, status="等待运行",
            logs=[], overall=None, chart_path="",
            log_v=test_state["log_v"] + 1, chart_v=test_state["chart_v"] + 1,
        )
        RUNTIME.update(model=None, validation_raw=None, export_dir=None)
    threading.Thread(target=_run_training, args=(params,), daemon=True).start()
    return jsonify({"ok": True, "params": params})


@APP.route("/api/export/start", methods=["POST"])
def api_export_start():
    with STATE_LOCK:
        if STATE["training"]["running"]:
            return jsonify({"ok": False, "error": "训练尚未完成"}), 400
        if STATE["export"]["running"]:
            return jsonify({"ok": False, "error": "正在导出中"}), 409
        model = RUNTIME.get("model")
        validation_raw = RUNTIME.get("validation_raw")
        class_names = list(RUNTIME.get("class_names") or [])
        export_dir = RUNTIME.get("export_dir")
        if model is None or not export_dir:
            return jsonify({"ok": False, "error": "请先完成模型训练"}), 400
        export = STATE["export"]
        export.update(
            running=True, done=False, error=None, progress=0,
            info="正在导出 TFLite 模型...", model_path="", size_kb=None,
            v=export["v"] + 1,
        )
    threading.Thread(
        target=_run_export,
        args=(model, validation_raw, class_names, export_dir),
        daemon=True,
    ).start()
    return jsonify({"ok": True})


@APP.route("/api/test/start", methods=["POST"])
def api_test_start():
    data = request.get_json(silent=True) or {}
    try:
        model_path = resolve_path(data.get("model_path", ""))
        if not model_path or not os.path.isfile(model_path):
            raise ValueError("找不到模型文件，请先导出或选择已有 .tflite 模型")
        raw_test_dir = (data.get("test_dir") or "").strip()
        if raw_test_dir:
            test_dir = resolve_path(raw_test_dir)
        else:
            working_dir = RUNTIME.get("working_dir") or ""
            test_dir = os.path.join(working_dir, "test") if working_dir else ""
        if not test_dir or not os.path.isdir(test_dir):
            raise ValueError("测试集目录不存在，请检查路径")
        with STATE_LOCK:
            if STATE["test"]["running"]:
                raise ValueError("正在评估中")
            test_state = STATE["test"]
            test_state.update(
                running=True, done=False, error=None, progress=0, status="正在评估...",
                logs=["开始测试集评估...", f"模型: {model_path}", f"测试目录: {test_dir}"],
                overall=None, chart_path="",
                log_v=test_state["log_v"] + 1, chart_v=test_state["chart_v"] + 1,
            )
            RUNTIME["last_model_path"] = model_path
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    threading.Thread(target=_run_test, args=(model_path, test_dir), daemon=True).start()
    return jsonify({"ok": True, "model_path": model_path, "test_dir": test_dir})


@APP.route("/api/fs/list")
def api_fs_list():
    """List server-side directories (and .tflite files) for the in-page picker."""
    raw = (request.args.get("path") or "").strip()
    mode = request.args.get("mode", "dirs")
    if mode not in ("dirs", "files"):
        mode = "dirs"
    resolved = resolve_path(raw) if raw else ""
    base = resolved if resolved and os.path.isdir(resolved) else ""
    if not base:
        home_datasets = os.path.expanduser("~/Datasets")
        if os.path.isdir(home_datasets):
            base = home_datasets
        elif resolved and os.path.isfile(resolved):
            base = os.path.dirname(resolved)
        else:
            base = os.path.expanduser("~")
    base = os.path.abspath(base)
    entries = []
    try:
        for entry in os.scandir(base):
            name = entry.name
            if name.startswith("."):
                continue
            try:
                is_dir = entry.is_dir()
            except OSError:
                continue
            if is_dir:
                entries.append({"name": name, "path": entry.path, "type": "dir"})
            elif mode == "files" and entry.is_file() and name.lower().endswith(".tflite"):
                entries.append({"name": name, "path": entry.path, "type": "file"})
    except OSError as exc:
        return jsonify({"error": f"无法读取目录: {exc}"}), 400
    entries.sort(key=lambda item: (0 if item["type"] == "dir" else 1, item["name"].lower()))
    parent = os.path.dirname(base)
    if parent == base:
        parent = ""
    shortcuts = []
    for label, candidate in (
        ("主目录", os.path.expanduser("~")),
        ("Datasets", os.path.expanduser("~/Datasets")),
        ("项目根目录", str(PROJECT_ROOT)),
        ("模型输出", str(PROJECT_ROOT / "model")),
        ("训练输出", str(PROJECT_ROOT / "train")),
    ):
        if os.path.isdir(candidate):
            shortcuts.append({"label": label, "path": os.path.abspath(candidate)})
    return jsonify({
        "path": base,
        "parent": parent,
        "entries": entries,
        "shortcuts": shortcuts,
        "mode": mode,
    })


@APP.route("/api/artifact/<name>")
def api_artifact(name):
    with STATE_LOCK:
        export_dir = RUNTIME.get("export_dir") or ""
        test_chart = STATE["test"].get("chart_path") or ""
    mapping = {
        "confusion_matrix": os.path.join(export_dir, "confusion_matrix.png"),
        "training_curves": os.path.join(export_dir, "training_curves.png"),
        "test_chart": test_chart,
    }
    path = mapping.get(name, "")
    if path and os.path.isfile(path):
        response = send_file(path, conditional=False, max_age=0)
        response.headers["Cache-Control"] = "no-store"
        return response
    return ("", 404)


@APP.route("/api/download/model")
def api_download_model():
    with STATE_LOCK:
        path = STATE["export"].get("model_path") or RUNTIME.get("last_model_path", "")
    if path and os.path.isfile(path):
        return send_file(path, as_attachment=True, download_name="model.tflite")
    return ("", 404)


@APP.route("/api/download/labels")
def api_download_labels():
    with STATE_LOCK:
        export_dir = RUNTIME.get("export_dir") or ""
    path = os.path.join(export_dir, "labels.txt")
    if path and os.path.isfile(path):
        return send_file(path, as_attachment=True, download_name="labels.txt")
    return ("", 404)


# --------------------------------------------------------------------------- entrypoint

def main():
    is_wsl = "microsoft" in platform.release().lower()
    default_host = "0.0.0.0" if is_wsl else "127.0.0.1"
    parser = argparse.ArgumentParser(description="Start the Web UI for image classification training.")
    parser.add_argument(
        "--host", default=default_host,
        help=f"Bind host (default: {default_host}; use 0.0.0.0 for WSL forwarding / LAN access)",
    )
    parser.add_argument("--port", type=int, default=7860, help="Port (default: 7860)")
    args = parser.parse_args()
    print("=" * 60)
    print(f"Web UI 已启动: http://localhost:{args.port}")
    if args.host == "127.0.0.1":
        print("当前仅监听本机 (127.0.0.1)；如需局域网访问请使用 --host 0.0.0.0。")
    else:
        print("在浏览器中打开上述地址即可（WSL2 会自动转发 localhost）。")
    print("按 Ctrl+C 停止服务。")
    print("=" * 60)
    APP.run(host=args.host, port=args.port, threaded=True, use_reloader=False, debug=False)


if __name__ == "__main__":
    main()
