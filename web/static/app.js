(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const ALPHA_OPTIONS = {
    MobileNetV1: ["0.25", "0.50", "0.75", "1.0"],
    MobileNetV2: ["0.35", "0.50", "0.75", "1.0", "1.3", "1.4"],
  };

  const ui = {
    currentTab: "data",
    datasetInspected: false,
    trainHandled: true,
    exportHandled: true,
    testHandled: true,
    lastTrainError: null,
    lastExportError: null,
    lastTestError: null,
    lastCurveV: -1,
    lastCmV: -1,
    lastTestChartV: -1,
    lastTrainLogV: -1,
    lastTestLogV: -1,
    modelPathEdited: false,
    testDirEdited: false,
  };

  function setTab(tab) {
    ui.currentTab = tab;
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === tab);
    });
    document.querySelectorAll(".page").forEach((page) => {
      page.classList.toggle("active", page.id === `page-${tab}`);
    });
    window.scrollTo(0, 0);
  }

  // ---------------- modal dialogs (in-page, always centered)
  const modalOverlay = $("modalOverlay");
  function showModal(level, title, text) {
    const badge = $("modalBadge");
    badge.className = `badge ${level}`;
    badge.textContent = level === "error" ? "×" : level === "warning" ? "!" : "i";
    $("modalTitle").textContent = title;
    $("modalBody").textContent = text;
    modalOverlay.classList.remove("hidden");
    $("modalOkBtn").focus();
  }
  function hideModal() { modalOverlay.classList.add("hidden"); }

  const imageOverlay = $("imageOverlay");
  const pickerOverlay = $("pickerOverlay");
  function showImageModal(title, src) {
    $("imageModalTitle").textContent = title;
    $("imageModalImg").src = src;
    imageOverlay.classList.remove("hidden");
  }
  function hideImageModal() { imageOverlay.classList.add("hidden"); }

  $("modalOkBtn").addEventListener("click", hideModal);
  modalOverlay.addEventListener("click", (e) => { if (e.target === modalOverlay) hideModal(); });
  $("imageCloseBtn").addEventListener("click", hideImageModal);
  imageOverlay.addEventListener("click", (e) => { if (e.target === imageOverlay) hideImageModal(); });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (!pickerOverlay.classList.contains("hidden")) { closePicker(); e.preventDefault(); }
      else if (!imageOverlay.classList.contains("hidden")) { hideImageModal(); e.preventDefault(); }
      else if (!modalOverlay.classList.contains("hidden")) { hideModal(); e.preventDefault(); }
    } else if (e.key === "Enter") {
      if (!imageOverlay.classList.contains("hidden")) { hideImageModal(); e.preventDefault(); }
      else if (!modalOverlay.classList.contains("hidden")) { hideModal(); e.preventDefault(); }
    }
  });

  async function fetchJSON(url, options = {}) {
    const resp = await fetch(url, { cache: "no-store", ...options });
    let data = null;
    try { data = await resp.json(); } catch (e) { data = null; }
    if (!resp.ok) throw new Error((data && data.error) || `请求失败 (${resp.status})`);
    return data;
  }

  // ---------------- server-side folder / file picker
  const pickerState = { mode: "dirs", path: "", parent: "", onSelect: null };

  function closePicker() {
    pickerOverlay.classList.add("hidden");
    pickerState.onSelect = null;
  }

  function choosePickerPath(path) {
    const callback = pickerState.onSelect;
    closePicker();
    if (callback) callback(path);
  }

  function renderPickerShortcuts(shortcuts) {
    const wrap = $("pickerShortcuts");
    wrap.innerHTML = "";
    (shortcuts || []).forEach((item) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "shortcut-chip";
      chip.textContent = item.label;
      chip.title = item.path;
      chip.addEventListener("click", () => loadPickerPath(item.path));
      wrap.appendChild(chip);
    });
  }

  function renderPickerEntries(data) {
    const list = $("pickerList");
    list.innerHTML = "";
    pickerState.path = data.path;
    pickerState.parent = data.parent || "";
    $("pickerPathInput").value = data.path;
    $("pickerUpBtn").disabled = !pickerState.parent;
    renderPickerShortcuts(data.shortcuts);
    const entries = data.entries || [];
    if (!entries.length) {
      const empty = document.createElement("div");
      empty.className = "picker-empty";
      empty.textContent = pickerState.mode === "files"
        ? "当前目录下没有子文件夹或 .tflite 文件"
        : "当前目录下没有子文件夹";
      list.appendChild(empty);
      return;
    }
    entries.forEach((entry) => {
      const row = document.createElement("div");
      row.className = `picker-entry ${entry.type === "dir" ? "dir" : "file"}`;
      const icon = document.createElement("span");
      icon.className = "entry-icon";
      icon.textContent = entry.type === "dir" ? "▸" : "•";
      const name = document.createElement("span");
      name.className = "entry-name";
      name.textContent = entry.name;
      const type = document.createElement("span");
      type.className = "entry-type";
      type.textContent = entry.type === "dir" ? "文件夹" : "模型";
      row.appendChild(icon);
      row.appendChild(name);
      row.appendChild(type);
      row.addEventListener("click", () => {
        if (entry.type === "dir") loadPickerPath(entry.path);
        else choosePickerPath(entry.path);
      });
      list.appendChild(row);
    });
  }

  async function loadPickerPath(path) {
    const list = $("pickerList");
    list.innerHTML = '<div class="picker-empty">加载中...</div>';
    try {
      const query = `mode=${encodeURIComponent(pickerState.mode)}&path=${encodeURIComponent(path || "")}`;
      const data = await fetchJSON(`/api/fs/list?${query}`);
      renderPickerEntries(data);
    } catch (err) {
      list.innerHTML = "";
      const empty = document.createElement("div");
      empty.className = "picker-empty";
      empty.textContent = `无法读取目录: ${err.message}`;
      list.appendChild(empty);
    }
  }

  function openPicker(title, mode, startPath, onSelect) {
    pickerState.mode = mode;
    pickerState.onSelect = onSelect;
    $("pickerTitle").textContent = title;
    const isFileMode = mode === "files";
    $("pickerSelectBtn").classList.toggle("hidden", isFileMode);
    $("pickerHint").textContent = isFileMode
      ? "进入模型所在文件夹后，点击 .tflite 文件选择"
      : "点击文件夹进入，点击“选择当前文件夹”确认";
    pickerOverlay.classList.remove("hidden");
    loadPickerPath(startPath || "");
  }

  $("browseDatasetBtn").addEventListener("click", () => {
    openPicker("选择数据集目录", "dirs", $("datasetPath").value.trim(), (path) => {
      $("datasetPath").value = path;
      inspectDataset();
    });
  });
  $("browseModelBtn").addEventListener("click", () => {
    openPicker("选择 TFLite 模型文件", "files", $("modelPathInput").value.trim(), (path) => {
      $("modelPathInput").value = path;
      ui.modelPathEdited = true;
    });
  });
  $("browseTestDirBtn").addEventListener("click", () => {
    openPicker("选择测试集目录", "dirs", $("testDirInput").value.trim(), (path) => {
      $("testDirInput").value = path;
      ui.testDirEdited = true;
    });
  });
  $("pickerCloseBtn").addEventListener("click", closePicker);
  $("pickerCancelBtn").addEventListener("click", closePicker);
  pickerOverlay.addEventListener("click", (e) => { if (e.target === pickerOverlay) closePicker(); });
  $("pickerSelectBtn").addEventListener("click", () => {
    if (pickerState.path) choosePickerPath(pickerState.path);
  });
  $("pickerUpBtn").addEventListener("click", () => {
    if (pickerState.parent) loadPickerPath(pickerState.parent);
  });
  $("pickerGoBtn").addEventListener("click", () => loadPickerPath($("pickerPathInput").value.trim()));
  $("pickerPathInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); loadPickerPath($("pickerPathInput").value.trim()); }
  });

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => setTab(btn.dataset.tab));
  });

  // ---------------- dataset page
  function updateSplitSum() {
    const sum = ["splitTrain", "splitVal", "splitTest"]
      .map((id) => parseFloat($(id).value))
      .reduce((a, b) => a + (isNaN(b) ? 0 : b), 0);
    const el = $("splitSum");
    el.textContent = `总和: ${sum.toFixed(2)}`;
    el.classList.toggle("bad", Math.abs(sum - 1) > 1e-4);
  }
  ["splitTrain", "splitVal", "splitTest"].forEach((id) => $(id).addEventListener("input", updateSplitSum));

  function setSplitEnabled(enabled) {
    ["splitTrain", "splitVal", "splitTest"].forEach((id) => { $(id).disabled = !enabled; });
  }

  function renderPreview(data) {
    const grid = $("previewGrid");
    grid.innerHTML = "";
    if (!data.preview_count) {
      const empty = document.createElement("div");
      empty.className = "preview-empty";
      empty.textContent = (data.categories && data.categories.length)
        ? "类别文件夹中没有找到支持的图片文件"
        : "选择数据集后，这里会显示随机样本图片";
      grid.appendChild(empty);
      return;
    }
    for (let i = 0; i < data.preview_count; i++) {
      const item = document.createElement("div");
      item.className = "preview-item";
      const img = document.createElement("img");
      img.alt = (data.preview_labels && data.preview_labels[i]) || "";
      img.src = `/api/dataset/image/${i}?v=${data.preview_v}`;
      const label = document.createElement("div");
      label.className = "preview-label";
      label.textContent = img.alt;
      item.appendChild(img);
      item.appendChild(label);
      grid.appendChild(item);
    }
  }

  async function inspectDataset() {
    const path = $("datasetPath").value.trim();
    const statusEl = $("datasetStatus");
    if (!path) {
      statusEl.className = "status-banner error";
      statusEl.textContent = "请先输入数据集目录路径";
      return null;
    }
    statusEl.className = "status-banner info";
    statusEl.textContent = "正在检测数据集...";
    try {
      const data = await fetchJSON("/api/dataset/inspect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path }),
      });
      ui.datasetInspected = data.level === "ok";
      statusEl.className = `status-banner ${data.level || "info"}`;
      statusEl.textContent = data.status;
      setSplitEnabled(!!data.split_applicable);
      $("splitHint").textContent = data.split_applicable
        ? "当前数据集将按以上比例自动划分，划分结果保存在数据集目录下的 processed_dataset/（不修改原始文件）。"
        : "检测到已有划分目录，将直接复用现有 train/val，本比例配置不生效。";
      const cats = data.categories || [];
      const shown = cats.length <= 6 ? cats : [...cats.slice(0, 6), `... 共 ${cats.length} 类`];
      $("previewInfo").textContent = cats.length ? "类别: " + shown.join(", ") : "";
      renderPreview(data);
      return data;
    } catch (err) {
      ui.datasetInspected = false;
      statusEl.className = "status-banner error";
      statusEl.textContent = `检测失败: ${err.message}`;
      return null;
    }
  }
  $("inspectBtn").addEventListener("click", inspectDataset);
  $("datasetPath").addEventListener("keydown", (e) => { if (e.key === "Enter") inspectDataset(); });

  $("nextConfigBtn").addEventListener("click", async () => {
    const data = await inspectDataset();
    if (data && data.level === "ok") setTab("config");
  });

  // ---------------- config page
  function populateAlpha(modelType) {
    const select = $("alphaInput");
    const options = ALPHA_OPTIONS[modelType] || ALPHA_OPTIONS.MobileNetV2;
    select.innerHTML = "";
    options.forEach((value) => {
      const opt = document.createElement("option");
      opt.value = value;
      opt.textContent = value;
      select.appendChild(opt);
    });
    select.value = options[0];
  }
  $("modelType").addEventListener("change", () => populateAlpha($("modelType").value));
  $("runStage2").addEventListener("change", () => {
    $("stage2Panel").classList.toggle("hidden", !$("runStage2").checked);
  });

  function collectParams() {
    const num = (id) => parseFloat($(id).value);
    const int = (id) => parseInt($(id).value, 10);
    const lr = parseFloat($("lrInput").value);
    const lr2 = parseFloat($("lr2Input").value);
    if (isNaN(lr) || lr <= 0) throw new Error("第一阶段学习率不是有效数字");
    if (isNaN(lr2) || lr2 <= 0) throw new Error("第二阶段学习率不是有效数字");
    const split = ["splitTrain", "splitVal", "splitTest"].map((id) => num(id));
    if (split.some((v) => isNaN(v)) || Math.abs(split.reduce((a, b) => a + b, 0) - 1) > 1e-4) {
      throw new Error("训练集、验证集、测试集比例总和必须为 1.0");
    }
    const params = {
      base_dir: $("datasetPath").value.trim(),
      model_type: $("modelType").value,
      alpha: parseFloat($("alphaInput").value),
      img_size: int("imgSize"),
      batch_size: int("batchSize"),
      learning_rate: lr,
      learning_rate2: lr2,
      patience: int("patienceInput"),
      patience2: int("patience2Input"),
      dropout_rate: num("dropoutInput"),
      epochs_stage1: int("epoch1Input"),
      epochs_stage2: int("epoch2Input"),
      run_stage2: $("runStage2").checked,
      split_ratio: split,
    };
    ["img_size", "batch_size", "patience", "patience2", "dropout_rate", "epochs_stage1", "epochs_stage2"]
      .forEach((key) => { if (isNaN(params[key])) throw new Error(`参数 ${key} 无效`); });
    return params;
  }

  function resetResultImages() {
    for (const [imgId, phId, phText] of [
      ["cmImage", "cmPlaceholder", "训练完成后显示混淆矩阵"],
      ["curvesImage", "curvesPlaceholder", "训练完成后显示训练曲线"],
    ]) {
      const img = $(imgId);
      img.hidden = true;
      img.removeAttribute("src");
      $(phId).textContent = phText;
      $(phId).hidden = false;
    }
    ui.lastCmV = -1;
    ui.lastCurveV = -1;
  }

  function resetTrainVisuals() {
    $("trainLog").textContent = "";
    $("progressPct").textContent = "0%";
    $("trainProgressBar").style.width = "0%";
    const img = $("liveCurveImg");
    img.hidden = true;
    img.removeAttribute("src");
    $("liveCurvePlaceholder").hidden = false;
    ui.lastTrainLogV = -1;
    ui.lastCurveV = -1;
  }

  $("backDataBtn").addEventListener("click", () => setTab("data"));
  $("nextTrainBtn").addEventListener("click", () => {
    try { collectParams(); setTab("train"); }
    catch (err) { showModal("warning", "参数错误", err.message); }
  });

  $("startTrainBtn").addEventListener("click", async () => {
    let params;
    try { params = collectParams(); }
    catch (err) { showModal("warning", "参数错误", err.message); return; }
    const btn = $("startTrainBtn");
    btn.disabled = true;
    try {
      await fetchJSON("/api/train/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(params),
      });
      ui.trainHandled = false;
      ui.exportHandled = true;
      ui.testHandled = true;
      ui.lastTrainError = null;
      ui.lastExportError = null;
      ui.lastTestError = null;
      resetTrainVisuals();
      resetResultImages();
      $("bestAccValue").textContent = "—";
      $("exportStatusValue").textContent = "未导出";
      $("outputDir").textContent = "—";
      $("exportInfo").textContent = "等待训练完成...";
      $("exportProgressBar").style.width = "0%";
      $("exportPct").textContent = "0%";
      $("downloadModelLink").classList.add("hidden");
      $("downloadLabelsLink").classList.add("hidden");
      $("enlargeCmBtn").disabled = true;
      $("goTestBtn").disabled = true;
      setTab("train");
    } catch (err) {
      showModal("error", "无法开始训练", err.message);
    } finally {
      btn.disabled = false;
    }
  });
  $("backConfigBtn").addEventListener("click", () => setTab("config"));
  $("viewResultsBtn").addEventListener("click", () => setTab("result"));

  // ---------------- result page
  $("exportBtn").addEventListener("click", async () => {
    const btn = $("exportBtn");
    btn.disabled = true;
    try {
      await fetchJSON("/api/export/start", { method: "POST" });
      ui.exportHandled = false;
      ui.lastExportError = null;
      $("exportInfo").textContent = "正在导出 TFLite 模型...";
      $("exportProgressBar").style.width = "0%";
      $("exportPct").textContent = "0%";
    } catch (err) {
      btn.disabled = false;
      showModal("error", "导出失败", err.message);
    }
  });
  $("copyDirBtn").addEventListener("click", async () => {
    const dir = $("outputDir").textContent.trim();
    if (!dir || dir === "—") { showModal("warning", "暂无输出目录", "请先完成训练。"); return; }
    try {
      await navigator.clipboard.writeText(dir);
      showModal("info", "已复制", dir);
    } catch (err) {
      showModal("info", "输出路径", dir);
    }
  });
  $("goTestBtn").addEventListener("click", () => setTab("test"));
  $("enlargeCmBtn").addEventListener("click", () => {
    const state = window.__lastState;
    if (!state) return;
    showImageModal("混淆矩阵（验证集）",
      `/api/artifact/confusion_matrix?v=${state.training.cm_v}&t=${Date.now()}`);
  });

  // ---------------- test page
  $("modelPathInput").addEventListener("input", () => { ui.modelPathEdited = true; });
  $("testDirInput").addEventListener("input", () => { ui.testDirEdited = true; });
  $("runTestBtn").addEventListener("click", async () => {
    const modelPath = $("modelPathInput").value.trim();
    const testDir = $("testDirInput").value.trim();
    const btn = $("runTestBtn");
    btn.disabled = true;
    try {
      const data = await fetchJSON("/api/test/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_path: modelPath, test_dir: testDir }),
      });
      ui.testHandled = false;
      ui.lastTestError = null;
      $("modelPathInput").value = data.model_path || modelPath;
      $("testDirInput").value = data.test_dir || testDir;
      $("testLog").textContent = "";
      $("testStatus").textContent = "正在评估...";
      $("testProgressBar").style.width = "0%";
      $("testPct").textContent = "0%";
      const img = $("testChartImage");
      img.hidden = true;
      img.removeAttribute("src");
      $("testChartPlaceholder").hidden = false;
      $("testChartPlaceholder").textContent = "正在评估，请稍候...";
      ui.lastTestLogV = -1;
      ui.lastTestChartV = -1;
    } catch (err) {
      btn.disabled = false;
      showModal("error", "评估失败", err.message);
    }
  });

  async function loadModels() {
    try {
      const models = await fetchJSON("/api/models");
      const list = $("modelList");
      list.innerHTML = "";
      models.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m.path;
        list.appendChild(opt);
      });
    } catch (err) { /* ignore */ }
  }

  // ---------------- state polling / rendering
  function setImageState(imgId, placeholderId, src) {
    const img = $(imgId);
    const ph = $(placeholderId);
    img.onload = () => { img.hidden = false; ph.hidden = true; };
    img.onerror = () => { img.hidden = true; ph.hidden = false; };
    img.src = src;
  }

  function applyState(state) {
    window.__lastState = state;
    $("deviceInfo").textContent = state.device || "";

    const training = state.training;
    const exportState = state.export;
    const testState = state.test;

    $("trainStatus").textContent = training.status || "准备就绪";
    $("progressPct").textContent = `${training.progress || 0}%`;
    $("trainProgressBar").style.width = `${training.progress || 0}%`;
    $("startTrainBtn").disabled = !!training.running;
    $("viewResultsBtn").disabled = !(training.done && !training.running);
    $("bestAccValue").textContent = training.best_val_acc != null
      ? `${(training.best_val_acc * 100).toFixed(2)}%` : "—";
    $("outputDir").textContent = training.export_dir || "—";

    const logBox = $("trainLog");
    const nearBottom = logBox.scrollHeight - logBox.scrollTop - logBox.clientHeight < 40;
    if (training.log_v !== ui.lastTrainLogV) {
      ui.lastTrainLogV = training.log_v;
      logBox.textContent = (training.logs || []).join("\n");
      if (nearBottom) logBox.scrollTop = logBox.scrollHeight;
    }

    if (training.curve_v !== ui.lastCurveV) {
      ui.lastCurveV = training.curve_v;
      if (training.export_dir && (training.running || training.done)) {
        setImageState("liveCurveImg", "liveCurvePlaceholder",
          `/api/artifact/training_curves?v=${training.curve_v}&t=${Date.now()}`);
      }
    } else if (!training.export_dir) {
      $("liveCurveImg").hidden = true;
      $("liveCurvePlaceholder").hidden = false;
    }

    if (training.done && training.cm_v !== ui.lastCmV) {
      ui.lastCmV = training.cm_v;
      setImageState("cmImage", "cmPlaceholder",
        `/api/artifact/confusion_matrix?v=${training.cm_v}&t=${Date.now()}`);
      setImageState("curvesImage", "curvesPlaceholder",
        `/api/artifact/training_curves?v=${training.curve_v}&t=${Date.now()}`);
      ui.lastCurveV = training.curve_v;
      $("enlargeCmBtn").disabled = false;
    }

    $("exportStatusValue").textContent = exportState.running ? "导出中"
      : exportState.done ? "已导出"
      : exportState.error ? "导出失败" : (training.done ? "待导出" : "未导出");
    $("exportProgressBar").style.width = `${exportState.progress || 0}%`;
    $("exportPct").textContent = `${exportState.progress || 0}%`;
    $("exportInfo").textContent = exportState.info || "等待训练完成...";
    $("exportBtn").disabled = !(training.done && !training.running) || !!exportState.running;
    $("downloadModelLink").classList.toggle("hidden", !exportState.done);
    $("downloadLabelsLink").classList.toggle("hidden", !exportState.done);
    if (exportState.done) {
      $("downloadModelLink").href = `/api/download/model?v=${exportState.v}`;
      $("downloadLabelsLink").href = `/api/download/labels?v=${exportState.v}`;
    }
    $("goTestBtn").disabled = !(training.done && !training.running);

    $("testStatus").textContent = testState.status || "等待运行";
    $("testProgressBar").style.width = `${testState.progress || 0}%`;
    $("testPct").textContent = `${testState.progress || 0}%`;
    $("runTestBtn").disabled = !!testState.running;
    const testLogBox = $("testLog");
    const testNearBottom = testLogBox.scrollHeight - testLogBox.scrollTop - testLogBox.clientHeight < 40;
    if (testState.log_v !== ui.lastTestLogV) {
      ui.lastTestLogV = testState.log_v;
      testLogBox.textContent = (testState.logs || []).join("\n");
      if (testNearBottom) testLogBox.scrollTop = testLogBox.scrollHeight;
    }
    if (testState.done && testState.chart_v !== ui.lastTestChartV && testState.chart_path) {
      ui.lastTestChartV = testState.chart_v;
      setImageState("testChartImage", "testChartPlaceholder",
        `/api/artifact/test_chart?v=${testState.chart_v}&t=${Date.now()}`);
    }

    if (!ui.modelPathEdited && exportState.model_path) {
      $("modelPathInput").value = exportState.model_path;
    }
    if (!ui.testDirEdited && !$("testDirInput").value && state.default_test_dir) {
      $("testDirInput").value = state.default_test_dir;
    }

    if (!training.running && training.done && !ui.trainHandled) {
      ui.trainHandled = true;
      showModal("info", "训练完成", "模型训练已完成！\n请前往“结果与导出”页面查看结果并导出 TFLite 模型。");
      setTab("result");
    }
    if (!exportState.running && exportState.done && !ui.exportHandled) {
      ui.exportHandled = true;
      showModal("info", "导出成功", "TFLite 模型与标签文件已导出成功！\n可在“模型测试”页面运行评估。");
    }
    if (!testState.running && testState.done && !ui.testHandled) {
      ui.testHandled = true;
      const overall = testState.overall != null ? `\n整体测试准确率: ${testState.overall.toFixed(2)}%` : "";
      showModal("info", "评估完成", `测试集评估已完成。${overall}`);
    }

    if (training.error && training.error !== ui.lastTrainError) {
      ui.lastTrainError = training.error;
      showModal("error", "训练失败", training.error);
    }
    if (exportState.error && exportState.error !== ui.lastExportError) {
      ui.lastExportError = exportState.error;
      showModal("error", "导出失败", exportState.error);
    }
    if (testState.error && testState.error !== ui.lastTestError) {
      ui.lastTestError = testState.error;
      showModal("error", "评估失败", testState.error);
    }
  }

  async function pollState() {
    try {
      const state = await fetchJSON("/api/state");
      applyState(state);
    } catch (err) {
      // Keep polling silently on transient errors.
    }
  }

  function applyDefaults(defaults) {
    if (!defaults) return;
    if (defaults.base_dir && !$("datasetPath").value) $("datasetPath").value = defaults.base_dir;
    $("modelType").value = defaults.model_type || "MobileNetV2";
    populateAlpha($("modelType").value);
    if (defaults.alpha != null) $("alphaInput").value = String(defaults.alpha);
    $("imgSize").value = defaults.img_size;
    $("batchSize").value = defaults.batch_size;
    $("lrInput").value = defaults.learning_rate;
    $("lr2Input").value = defaults.learning_rate2;
    $("dropoutInput").value = defaults.dropout_rate;
    $("epoch1Input").value = defaults.epochs_stage1;
    $("epoch2Input").value = defaults.epochs_stage2;
    $("patienceInput").value = defaults.patience;
    $("patience2Input").value = defaults.patience2;
    $("runStage2").checked = !!defaults.run_stage2;
    $("stage2Panel").classList.toggle("hidden", !defaults.run_stage2);
    const ratio = defaults.split_ratio || [0.75, 0.2, 0.05];
    $("splitTrain").value = ratio[0];
    $("splitVal").value = ratio[1];
    $("splitTest").value = ratio[2];
    updateSplitSum();
  }

  async function init() {
    updateSplitSum();
    try {
      const state = await fetchJSON("/api/state");
      applyDefaults(state.defaults);
      ui.trainHandled = !!state.training.done;
      ui.exportHandled = !!state.export.done;
      ui.testHandled = !!state.test.done;
      applyState(state);
    } catch (err) {
      showModal("error", "无法连接服务", "无法获取初始状态，请确认服务已启动。");
    }
    loadModels();
    setInterval(pollState, 800);
  }

  init();
})();
