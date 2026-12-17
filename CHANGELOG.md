# 更新日志 / Change Log

---

## [2026-12-17] 补充 CI 流程 / Added CI Workflow

### 中文 (CN)
- 新增 GitHub Actions 工作流 `.github/workflows/ci.yml`：
  - `static` 任务：Python 语法检查、JS 语法检查（Node）、前端静态一致性检查（DOM ID 引用、Qt 残留检查）。
  - `tests` 任务：在 Ubuntu 22.04 与 Windows 双平台上安装依赖并运行测试套件。
- 新增 `tests/` 测试套件（`unittest`）：
  - `tests/test_static.py`：前端资源、DOM ID、Qt 移除状态检查。
  - `tests/test_webui.py`：数据集检测与预览、目录浏览接口、训练参数校验、自动划分、以及 1+1 epoch 的完整端到端流程（训练 → 导出 TFLite → 下载 → 测试集评估）。
- `.gitignore` 移除 `.github` 忽略项；README 添加 CI 徽章；模型构建支持 `weights=None` 以便离线测试。

### English (EN)
- Added GitHub Actions workflow `.github/workflows/ci.yml`:
  - `static` job: Python syntax check, JavaScript syntax check (Node), static frontend consistency checks (DOM ID references, Qt removal checks).
  - `tests` job: installs dependencies and runs the test suite on both Ubuntu 22.04 and Windows.
- Added `tests/` suite (`unittest`):
  - `tests/test_static.py`: frontend assets, DOM IDs and Qt-removal checks.
  - `tests/test_webui.py`: dataset inspection/preview, filesystem picker API, training validation, auto-splitting, and a full 1+1 epoch end-to-end pipeline (training -> TFLite export -> download -> test evaluation).
- Removed `.github` from `.gitignore`, added CI badge to README, and added optional `weights=None` to model builders for offline testing.

---

## [2026-12-17] 移除 Qt 界面，统一使用 Web UI / Removed Qt GUI, Web UI Only

### 中文 (CN)
- 删除 `qt/train_gui.py` 与 `train_gui.spec`，清理 `requirements.txt`、README/README_CN 与字体说明中的 PyQt5/Qt 相关内容。
- 后续统一通过 `python web/app.py` 启动 Web UI 使用。

### English (EN)
- Deleted `qt/train_gui.py` and `train_gui.spec`; cleaned PyQt5/Qt references from `requirements.txt`, README/README_CN and font docs.
- The Flask Web UI (`python web/app.py`) is now the unified interface.

---

## [2026-12-17] 新增轻量级 Web UI / Added Lightweight Web UI

### 中文 (CN)
- **新增 Flask Web UI**：`web/app.py` + `web/templates/index.html` + `web/static/`，运行 `python web/app.py` 后浏览器访问 `http://localhost:7860`。
- **功能完整**：数据集路径检测与样本预览、自动划分比例校验、MobileNet/alpha 动态配置、两阶段训练（含数据增强）实时进度与曲线、运行日志、混淆矩阵放大查看、TFLite INT8 导出与下载、测试集评估与各类别准确率图表。
- **无 Qt 依赖**：采用 Flask + 原生 HTML/CSS/JS，页面弹窗全部在浏览器内居中显示，不受 WSLg 窗口管理器影响；使用内置 Noto Sans SC 字体。
- **依赖与文档**：`requirements.txt` 增加 `Flask`，README 默认推荐 Web UI 启动方式。

### English (EN)
- **New Flask Web UI**: `web/app.py` + `web/templates/index.html` + `web/static/`. Run `python web/app.py` and open `http://localhost:7860`.
- **Full workflow**: dataset detection and sample preview, split-ratio validation, dynamic MobileNet/alpha configuration, two-stage training with live progress/curves/logs, confusion-matrix zoom view, TFLite INT8 export & download, test-set evaluation and per-class accuracy chart.
- **No Qt dependency**: Flask + vanilla HTML/CSS/JS with in-page centered modals unaffected by the WSLg window manager; bundled Noto Sans SC font used.
- **Deps & docs**: added `Flask` to `requirements.txt`; README recommends the Web UI by default.

---

## [2026-12-17] 修复训练流程与 GUI 稳定性问题 / Training Pipeline & GUI Stability Fixes

### 中文 (CN)
- **GUI 全面重构**：采用现代卡片式浅色主题与重新设计的导航/页面布局；数据集页面自动检测已有划分并实时显示类别/图片统计与样本预览；模型配置页使用下拉/数值控件与参数校验；训练页新增阶段进度、状态提示与实时日志；结果页新增最佳验证准确率、导出状态与输出目录摘要；测试页支持手动选择已有 `.tflite` 模型与测试目录。
- **内置开源可商用字体**：在 `assets/fonts/` 打包 Noto Sans SC（SIL OFL 1.1，附 `OFL.txt` 许可），GUI 启动时自动加载，换设备也能正常显示中文；PyInstaller 配置同步打入字体资源。
- **修复数据增强缓存问题**：缓存原始图像后再应用增强，确保每个 epoch 重新随机增强；训练脚本与 GUI 各阶段使用独立缓存文件，并在训练开始前清理旧缓存；GUI 第二阶段现已真正启用增强。
- **修复 `test/test.py` 崩溃**：`model.fit` 返回值赋给 `history`，移除阻塞的 `plt.show()`。
- **修复模型构建尺寸**：`train.py` 的 `build_model` 使用传入的 `img_size` 而非全局常量；TFLite 校准改用未缓存的 `validation_raw`。
- **修正输入归一化**：MobileNetV1/V2 ImageNet 权重期望输入范围为 [-1, 1]，将模型内 `Rescaling(1/255)` 改为 `Rescaling(1/127.5, offset=-1)`；`train.py` 新增 `--base-dir/--epochs1/--epochs2/--batch-size/--img-size` 命令行参数。
- **统一评估实现**：`modules/model_test_utils.py` 改为复用 `model_test.py`，消除约 240 行重复代码；修正 float 输入预处理范围，移除无意义的 EdgeTPU delegate 尝试，并关闭图表释放内存。
- **GUI 修复**：评估异常时正确恢复 `sys.stdout`；导出失败时正确恢复按钮状态；自动划分数据集后默认测试路径指向 `processed_dataset/test`；新增参数校验与跨平台打开文件夹；修复相对路径依赖当前工作目录的问题；移除不可达代码。
- **文档同步**：更新 README/README_CN 的输出目录与产物约定；移除未使用的 `opencv-Python` 依赖。

### English (EN)
- **GUI redesign**: modern card-based light theme and reworked navigation/pages; dataset page auto-detects existing splits and shows class/image statistics and sample previews; config page uses dropdown/spin controls with validation; training page shows stage progress, status and live logs; results page adds best validation accuracy, export status and output directory summary; test page supports choosing an existing `.tflite` model and test directory.
- **Bundled open-source font**: ships Noto Sans SC in `assets/fonts/` (SIL OFL 1.1, `OFL.txt` included) and loads it at GUI startup so Chinese text renders on any machine; PyInstaller config packages the font resource.
- **Fixed augmentation caching**: cache raw images before applying augmentation so it is re-randomized every epoch; each training stage uses an independent cache file and stale caches are cleared at start; GUI stage 2 now actually applies augmentation.
- **Fixed `test/test.py` crash**: assigned `model.fit` result to `history` and removed blocking `plt.show()`.
- **Fixed model input size**: `train.py` `build_model` now builds with the passed `img_size`; TFLite calibration uses uncached `validation_raw`.
- **Corrected input normalization**: MobileNetV1/V2 ImageNet weights expect inputs in [-1, 1]; replaced the model's `Rescaling(1/255)` with `Rescaling(1/127.5, offset=-1)`; added CLI flags `--base-dir/--epochs1/--epochs2/--batch-size/--img-size` to `train.py`.
- **Unified evaluation implementation**: `modules/model_test_utils.py` now re-exports `model_test.py`, eliminating ~240 duplicated lines; corrected float preprocessing range, removed the meaningless EdgeTPU delegate attempt, and closed figures to free memory.
- **GUI fixes**: restore `sys.stdout` correctly on evaluation errors; restore export button state on failure; default test path points to `processed_dataset/test` after auto-splitting; added parameter validation and cross-platform folder opening; removed CWD-dependent relative paths and unreachable code.
- **Docs sync**: updated README/README_CN output folders/artifacts; removed unused `opencv-Python` dependency.

---

## [2026-05-14] 图形界面完善与评估分离 / GUI Enhancements & Evaluation Isolation

### 中文 (CN)
- **GUI 交互体验优化**：优化 PyQt5 训练界面布局，默认使用 1080p 缩放适配，修复了按钮黑色文字不可见的样式问题，统一了终端绿字输出，优化了底部进度条表现。
- **动态宽度系数选择**：模型配置界面中的宽度系数 (Alpha) 参数更改为下拉选框形式，并会根据 MobileNetV1 或 MobileNetV2 自动刷新两者的不同合法参数。
- **评估隔离重构**：将 GUI 测试专用的模型评估代码抽离至 `modules/model_test_utils.py`，与 CLI 核心执行代码分离，提高了项目的向后兼容性和代码健壮性。
- **配置与参数扩展**：模型配置界面新增第二阶段微调专属的学习率调整选项。
- **修复 TensorFlow 评估警告**：修复了在 TFLite 导出预热阶段数据集迭代抓取的缓存截断警告；修复了 GUI 在模型评估时因为返回值类型不匹配造成的程序崩溃；优雅释放 TFLite 解释器，消除了底层的 `Delegate ` 错误输出。

### English (EN)
- **GUI Interaction Optimizations**: Refined the PyQt5 training interface layout with 1080p scaling by default, fixed invisible black text in buttons via robust QSS, unified the terminal output font color to green, and improved progress bar stability.
- **Dynamic Width Multipliers**: The Alpha parameter in the GUI configuration has been converted to a dropdown combo box which dynamically updates available multiplier options based on MobileNetV1 or MobileNetV2 selections.
- **Evaluation Isolation**: Extracted GUI-specific model test code into `modules/model_test_utils.py`, separating it from the main CLI workflows for improved backward compatibility.
- **Expanded Configurations**: Added specific learning rate input option for the Phase 2 fine-tuning within the GUI settings.
- **TF Evaluation Warnings Resolved**: Fixed Dataset pipeline caching truncation warnings during TFLite extraction, rectified tuple unpacking crashes in GUI evaluations, and cleanly garbage-collected the TFLite Interpreter to prevent missing Delegate library spam.

---

## [2026-05-09] 深度代码精简与工作流一致性优化 / Deep Code Streamlining & Workflow Consistency

### 中文 (CN)
- **遵循 Karpathy 准则**：对全库代码（`train.py`, `train.ipynb`, `test/test.py`, `lib/`）进行了深度精简，减少冗余操作，保持“外科手术式”修改。
- **文件管理简化**：移除所有冗余的中间文件移动与删除逻辑。现在所有输出（h5, TFLite, 日志, 图表）直接保存至 `train/train_<timestamp>` 文件夹。
- **内存管理优化**：在 Notebook 和脚本中移除了冗余的模型重载操作，复用内存中的模型对象，减少磁盘 I/O。
- **目录结构变更**：根目录下的模型存储文件夹由 `model/` 改为 `train/`。
- **输出名称标准化**：所有导出文件夹内的 TFLite 文件统一命名为 `model.tflite`。
- **绘图逻辑重构**：`polt_improved.py` 逻辑抽象化，通过指标映射减少重复代码。

### English (EN)
- **Adhered to Karpathy Guidelines**: Performed deep code streamlining across the entire repository (`train.py`, `train.ipynb`, `test/test.py`, `lib/`) to minimize redundancy.
- **Simplified File Management**: Removed redundant intermediate file moving and deletion logic. All outputs (h5, TFLite, logs, plots) are now saved directly to the target timestamped folder.
- **Memory Management**: Eliminated redundant model reloads in both Notebook and scripts, reusing in-memory objects to reduce disk I/O.
- **Standardized Output Naming**: All exported TFLite files are now consistently named `model.tflite` within their respective folders.
- **Plotting Logic Refactor**: Abstracted logic in `polt_improved.py` using metric mapping to reduce code duplication.

---

## [2026-05-07] 工作流优化与脚本重构 / Workflow Optimization & Script Refactor

### 中文 (CN)
- **量化工具优化**：`train.py` 和 `train.ipynb` 现在自动归档 `stage1` 和 `stage2` 的 `.h5` 模型文件到独立导出文件夹中，并自动删除临时文件。
- **鲁棒的 TFLite 评估**：`model_test.py` 现在支持自动检测并处理 `uint8` 或 `float32` 输出类型的量化模型。
- **流程精简**：重构了导出管道，确保工作区目录整洁。
- **新增脚本**：新增 `train.py` —— 由 `train.ipynb` 重构的命令行训练与导出脚本。

### English (EN)
- **Quantization Tooling**: `train.py` and `train.ipynb` now automatically archive `stage1` and `stage2` `.h5` model files to export folders and clean up temporary files.
- **Robust TFLite Evaluation**: `model_test.py` now supports automatic detection and handling of both `uint8` and `float32` output types for quantized models.
- **Workflow Streamlining**: Refactored export pipeline to ensure a clean workspace directory.
- **New Scripts**: Added `train.py` — a command-line training and export script refactored from `train.ipynb`.

---

## [2026-04-30] 模型导出与测试流程优化 / Model Export & Testing Optimization

### 中文 (CN)
- **统一导出工作流**：模型现在被导出到以时间戳命名的独立子文件夹中，方便版本管理。
- **产物自动化管理**：自动将 `labels.txt`、中间阶段 `.h5` 文件、训练曲线和混淆矩阵保存至同一模型文件夹。
- **测试工具改进**：`model_test.py` 现在支持参数化调用，并自动将测试结果保存至模型目录。
- **Notebook 增强**：`train.ipynb` 新增测试单元格，可直接调用 `model_test.py` 进行逻辑统一的验证。
- **兼容性修复**：修复了 Python 3.8 不支持 `|` 类型联合语法的错误。
- **性能与稳定性**：确保数据预热时完整遍历，消除了 TensorFlow 的缓存截断警告。

### English (EN)
- **Unified Export Workflow**: Models are now exported into dedicated sub-folders named with timestamps.
- **Artifact Management**: Automatically saves `labels.txt`, intermediate `.h5` files, training curves, and confusion matrices into the same model folder.
- **Improved Testing**: `model_test.py` now supports parameter-based calls and automatically saves results to the model's directory.
- **Notebook Enhancements**: `train.ipynb` now includes a full testing cell calling `model_test.py` directly.
- **Compatibility**: Fixed type hinting issues for Python 3.8.
- **Stability**: Fixed dataset caching warnings by ensuring full iteration during warm-up.
