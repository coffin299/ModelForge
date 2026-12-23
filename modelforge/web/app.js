const state = {
  page: "image",
  characterId: null,
  character: null,
  loras: [],
  selectedLoras: {},
  result: null,
  sessionId: null,
  mvResultId: null,
  // 生成結果 ID ごとの、複数視点の情報。
  mvViews: {},
  mvRunning: false,
  mvCancel: false,
  // 現在の複数視点セッションを作ったときのキャラクター。
  sessionCharacterId: null,
  imageJobId: null,
  trainJobId: null,
  threedJob: null,
  previewArtifactId: null,
  blenderProjectId: null,
  results: [],
  setupModels: [],
  envFields: [],
  apiToken: "",
};

// 生成アセットのドラッグを、他のドラッグと区別する型。
const ASSET_DRAG_TYPE = "application/x-modelforge-asset";

const VIEW_SLOTS = [
  { keys: ["front"], label: "正面", input: "viewFront" },
  { keys: ["front_three_quarter", "three_quarter"], label: "斜め前", input: "viewThreeQuarter" },
  { keys: ["left_side", "left"], label: "左側面", input: "viewLeft" },
  { keys: ["right_side", "right"], label: "右側面", input: "viewRight" },
  { keys: ["back"], label: "背面", input: "viewBack" },
  { keys: ["face_closeup", "face"], label: "顔アップ", input: "viewFace" },
];

function formatBytes(value) {
  const size = Number(value);
  if (!Number.isFinite(size) || size < 0) return "--";
  if (size < 1024) return `${size} B`;
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KB`;
  if (size < 1024 * 1024 * 1024) return `${(size / (1024 * 1024)).toFixed(1)} MB`;
  return `${(size / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function setProgress(blockId, barId, labelId, ratio, text, indeterminate = false) {
  const block = document.getElementById(blockId);
  const bar = document.getElementById(barId);
  const label = document.getElementById(labelId);
  if (!block || !bar || !label) return;
  const known = Number.isFinite(ratio);
  const percent = known ? Math.max(0, Math.min(100, ratio * 100)) : 0;
  block.classList.toggle("is-indeterminate", Boolean(indeterminate) || !known);
  bar.style.width = `${percent}%`;
  label.textContent = text;
}

function jobProgressRatio(job) {
  if (!job) return null;
  if (job.progress == null || job.progress === "") return null;
  const value = Number(job.progress);
  if (!Number.isFinite(value)) return null;
  return value > 1 ? value / 100 : value;
}

function statusProgressRatio(status) {
  if (status === "completed") return 1;
  if (status === "failed" || status === "cancelled") return 0;
  if (status === "queued") return 0.05;
  if (status === "cancelling") return null;
  if (status === "running" || status === "preprocessing" || status === "generating" || status === "validating") {
    return null;
  }
  return null;
}

function ejectAfterUse() {
  const box = document.getElementById("ejectAfterUse");
  return box ? box.checked : true;
}

async function api(path, options = {}) {
  const headers = { "Content-Type": "application/json", ...(options.headers || {}) };
  const csrf = document.querySelector('meta[name="modelforge-env-csrf"]');
  // env 更新を画面操作に限定するため、HTML の CSRF 値を付ける。
  if (csrf && csrf.content) headers["X-ModelForge-Env-Csrf"] = csrf.content;
  const token = state.apiToken || sessionStorage.getItem("modelforgeApiToken") || "";
  // API トークン保存後は、同じ画面から認証ヘッダを付ける。
  if (token) {
    headers.Authorization = `Bearer ${token}`;
    headers["X-ModelForge-Token"] = token;
  }
  const response = await fetch(path, {
    ...options,
    headers,
  });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.detail || data.error || "request failed");
  }
  return data;
}

function setPage(page) {
  state.page = page;
  document.querySelectorAll(".page").forEach((node) => {
    node.classList.toggle("active", node.id === `page-${page}`);
  });
  document.querySelectorAll("#topTabs button, #sideNav button").forEach((node) => {
    node.classList.toggle("active", node.dataset.page === page);
  });
}

function selectedRadio(name, fallback) {
  const checked = document.querySelector(`input[name="${name}"]:checked`);
  return checked ? checked.value : fallback;
}

function applyResolution() {
  const [width, height] = document.getElementById("resolution").value.split("x");
  document.getElementById("width").value = width;
  document.getElementById("height").value = height;
}

function syncSelectValue(selectId, inputId) {
  const select = document.getElementById(selectId);
  const input = document.getElementById(inputId);
  // 一覧で選んだパスを入力欄へ写す。手入力中の値は空選択で消さない。
  if (select.value) input.value = select.value;
}

async function refreshEngineStatus(refresh = false) {
  // 手動更新のときだけ、キャッシュを使わず確認し直す。
  const status = await api(refresh ? "/api/engines?refresh=true" : "/api/engines");
  const box = document.getElementById("engineStatus");
  if (box) box.textContent = JSON.stringify(status, null, 2);
  showEngineNetworkRoute(status.network);
  return status;
}

// 同意欄の取得元と実際の経路が食い違わないよう、プロキシと CA 指定を表示する。
function showEngineNetworkRoute(network) {
  const node = document.getElementById("engineNetworkRoute");
  if (!node) return;
  // プロキシと CA 指定を「名前=値」の一覧にする。
  const entries = Object.entries({ ...(network?.proxies || {}), ...(network?.ca_env || {}) })
    .map(([name, value]) => `${name}=${value}`);
  node.textContent = entries.length
    ? `この PC の設定により、次を経由して取得します: ${entries.join(" / ")}`
    : "プロキシと CA の追加指定はありません。取得元へ直接接続します。";
}

async function refreshGpuStatus() {
  const status = await api("/api/gpu/status");
  const gpu = status.gpu || status;
  document.getElementById("gpuStatus").textContent = JSON.stringify(status, null, 2);
  document.getElementById("gpuName").textContent = gpu.name || "GPU 不明";
  const util = gpu.util_percent;
  document.getElementById("gpuUtil").textContent = util == null ? "--" : `${util}%`;
  document.getElementById("gpuUtilBar").style.width = `${util || 0}%`;
  if (gpu.total_mb && gpu.used_mb != null) {
    const usedGb = (gpu.used_mb / 1024).toFixed(1);
    const totalGb = (gpu.total_mb / 1024).toFixed(0);
    document.getElementById("gpuVram").textContent = `${usedGb} / ${totalGb} GB`;
    document.getElementById("gpuVramBar").style.width = `${Math.min(100, (gpu.used_mb / gpu.total_mb) * 100)}%`;
  } else {
    document.getElementById("gpuVram").textContent = "不明";
  }
}

async function refreshLlmStatus() {
  try {
    const status = await api("/api/llm/status");
    if (status.available) {
      document.getElementById("llmStatus").textContent = status.server_running
        ? "ローカル LLM 稼働中"
        : "ローカル LLM 起動可能";
    } else {
      // 別モデルのサーバに繋がっている場合は、理由を表示する。
      document.getElementById("llmStatus").textContent = status.detail
        || "LLM 未接続（GGUF を指定するか llama.cpp を起動してください）";
    }
  } catch (error) {
    document.getElementById("llmStatus").textContent = String(error);
  }
}

async function loadCharacters() {
  const data = await api("/api/characters");
  const select = document.getElementById("characterSelect");
  select.innerHTML = `<option value="">キャラクターを選択</option>`;
  for (const item of data.characters || []) {
    const option = document.createElement("option");
    option.value = item.character_id;
    option.textContent = item.name;
    select.appendChild(option);
  }
  if (state.characterId) select.value = state.characterId;
}

function renderCharacterAvatar(refs) {
  const avatar = document.getElementById("characterAvatar");
  // 入れ替えや × で外した画像は、アバターにも出さない。
  const approved = (refs || []).filter((item) => item.approved);
  const front = findReference(approved, ["front", "face_closeup", "face"]);
  // 正面参照があればアバターに使い、なければ未選択表示へ戻す。
  if (front) {
    avatar.innerHTML = `<img src="/api/references/${front.reference_id}/file" alt="character">`;
    return;
  }
  avatar.textContent = state.character ? (state.character.name || "?").slice(0, 2) : "未選択";
}

async function loadCharacter(characterId) {
  if (!characterId) {
    state.characterId = null;
    state.character = null;
    renderReferences([]);
    renderCharacterAvatar([]);
    fillViewsFromReferences([]);
    return;
  }
  state.characterId = characterId;
  state.character = await api(`/api/characters/${characterId}`);
  renderReferences(state.character.reference_images || []);
  renderCharacterAvatar(state.character.reference_images || []);
  fillViewsFromReferences(state.character.reference_images || []);
}

function findReference(refs, keys) {
  return refs.find((item) => keys.includes(item.view_id)) || null;
}

// 画像生成と 3D 生成の両方の枠へ、承認済み参照を表示する。
function renderReferences(refs) {
  const approved = (refs || []).filter((item) => item.approved);
  for (const rootId of ["referenceThumbs", "threedReferenceThumbs"]) {
    const root = document.getElementById(rootId);
    root.innerHTML = "";
    for (const slot of VIEW_SLOTS) {
      root.appendChild(referenceCard(slot, findReference(approved, slot.keys)));
    }
  }
  updateReferenceStatus();
}

function referenceModelReady() {
  return (state.setupModels || []).some((model) => model.id === "ip-adapter" && model.ready);
}

function hasFrontReference() {
  const refs = (state.character && state.character.reference_images) || [];
  return Boolean(findReference(refs.filter((item) => item.approved), ["front"]));
}

function shouldUseReference() {
  return document.getElementById("useReference").checked
    && document.getElementById("provider").value === "diffusers"
    && referenceModelReady()
    && hasFrontReference();
}

// 参照画像が生成に使われるかどうかを、押す前に分かるようにする。
function updateReferenceStatus() {
  const wanted = document.getElementById("useReference").checked;
  const diffusers = document.getElementById("provider").value === "diffusers";
  let text = "参照画像に似せて生成します。";
  if (!wanted) text = "プロンプトだけで生成します。";
  else if (!diffusers) text = "参照画像はローカル Diffusers だけで使えます。今はプロンプトだけで生成します。";
  else if (!referenceModelReady()) text = "参照用モデルが未取得のため、今はプロンプトだけで生成します。";
  else if (!hasFrontReference()) text = "正面の枠に画像を置くと、その画像に似せて生成します。今はプロンプトだけで生成します。";
  document.getElementById("referenceUseStatus").textContent = text;
  document.getElementById("getReferenceModelBtn").classList.toggle("hidden", referenceModelReady());
}

// 1 方向分の枠。生成アセットのドロップ先になる。
function referenceCard(slot, ref) {
  const card = document.createElement("div");
  card.className = "thumb";
  card.title = slot.label;
  if (ref) {
    card.innerHTML = `<img src="/api/references/${ref.reference_id}/file" alt="${slot.label}" draggable="false"><span class="check">✓</span><button type="button" class="remove" title="参照から外す">×</button>`;
    card.querySelector(".remove").onclick = () => saveReference(ref.image_path, ref.view_id, false);
  } else {
    card.innerHTML = `<div class="muted" style="padding:8px">${slot.label}</div>`;
  }
  card.ondragover = (event) => {
    // 生成アセット以外のドラッグは受け付けない。
    if (!event.dataTransfer.types.includes(ASSET_DRAG_TYPE)) return;
    event.preventDefault();
    card.classList.add("drag-over");
  };
  card.ondragleave = () => card.classList.remove("drag-over");
  card.ondrop = (event) => {
    event.preventDefault();
    card.classList.remove("drag-over");
    const imagePath = event.dataTransfer.getData(ASSET_DRAG_TYPE);
    if (imagePath) saveReference(imagePath, slot.keys[0], true);
  };
  return card;
}

// 参照画像はキャラクターに保存するので、未選択なら名前を聞いて作る。
async function ensureCharacter() {
  if (state.characterId) return true;
  const name = (window.prompt("参照画像を保存するキャラクター名を入力してください", "Character") || "").trim();
  if (!name) return false;
  const created = await api("/api/characters", {
    method: "POST",
    body: JSON.stringify({ name }),
  });
  state.characterId = created.character_id;
  await loadCharacters();
  return true;
}

// 承認は同じ方向の以前の参照と入れ替え、解除は画像を残して承認だけ外す。
async function saveReference(imagePath, viewId, approved) {
  const status = document.getElementById("referenceStatus");
  try {
    if (!(await ensureCharacter())) return;
    await api(`/api/characters/${state.characterId}/references`, {
      method: "POST",
      body: JSON.stringify({
        image_path: imagePath,
        view_id: viewId,
        approved,
        replace: approved,
      }),
    });
    await loadCharacter(state.characterId);
    status.textContent = approved
      ? "参照画像に設定しました。3D生成の入力に反映しています。"
      : "参照から外しました。";
  } catch (error) {
    status.textContent = `参照画像を保存できません: ${error.message || error}`;
  }
}

function fillViewsFromReferences(refs) {
  for (const slot of VIEW_SLOTS) {
    const approved = (refs || []).filter((item) => item.approved);
    const ref = findReference(approved, slot.keys);
    // 承認済み参照だけを 3D 入力欄へ入れる。
    document.getElementById(slot.input).value = ref ? ref.image_path : "";
  }
}

async function loadModels() {
  const scanned = await api("/api/image/models/scan", {
    method: "POST",
    body: JSON.stringify({ directories: [], compute_hash: false }),
  });
  const providerId = document.getElementById("provider").value;
  let remote = [];
  try {
    remote = (await api(`/api/image/providers/${providerId}/models`)).models || [];
  } catch (error) {
    remote = [];
  }
  const checkpoints = [];
  const vaes = [];
  const llms = [];
  for (const item of scanned.models || []) {
    const value = item.file_path || item.name;
    if (item.model_type === "vae") vaes.push(value);
    else if (item.model_type === "gguf") llms.push(value);
    // LoRA などは Checkpoint 一覧へ混ぜない。
    else if (["lora", "embedding", "controlnet", "other"].includes(item.model_type)) continue;
    else checkpoints.push(value);
  }
  for (const item of remote) {
    checkpoints.push(item.name || item.model_id);
  }
  fillSelect("checkpointSelect", checkpoints, "未指定");
  fillSelect("vaeSelect", vaes, "未指定");
  fillSelect("llmSelect", llms, "未指定");
  await restoreModelPrefs();
}

async function restoreModelPrefs() {
  const prefs = await api("/api/ui/prefs");
  applySavedModel("checkpointSelect", "checkpoint", prefs.checkpoint_path);
  applySavedModel("vaeSelect", "vae", prefs.vae_path);
  applySavedModel("llmSelect", "llmModelPath", prefs.llm_model_path);
}

function applySavedModel(selectId, inputId, value) {
  const text = value || "";
  const select = document.getElementById(selectId);
  const input = document.getElementById(inputId);
  // 保存済みパスを入力欄へ戻す。
  input.value = text;
  if ([...select.options].some((option) => option.value === text)) {
    select.value = text;
  }
}

async function saveModelPrefs() {
  const status = document.getElementById("prefsStatus");
  try {
    await api("/api/ui/prefs", {
      method: "PUT",
      body: JSON.stringify({
        checkpoint_path: document.getElementById("checkpoint").value,
        vae_path: document.getElementById("vae").value,
        llm_model_path: document.getElementById("llmModelPath").value,
      }),
    });
    if (status) {
      status.textContent = "";
    }
  } catch (error) {
    // 保存失敗を握り潰さず、理由を画面へ出す。
    if (status) {
      status.textContent = `モデルパスを保存できません: ${error.message || error}`;
    }
    throw error;
  }
}

function fillSelect(id, values, emptyLabel) {
  const select = document.getElementById(id);
  const unique = [...new Set(values.filter(Boolean))];
  select.innerHTML = `<option value="">${emptyLabel}</option>`;
  for (const value of unique) {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value;
    select.appendChild(option);
  }
}

async function loadLoras() {
  const data = await api("/api/loras");
  state.loras = data.loras || [];
  const root = document.getElementById("loraList");
  root.innerHTML = "";
  if (!state.loras.length) {
    root.innerHTML = `<p class="muted">登録済み LoRA はありません。</p>`;
    return;
  }
  for (const lora of state.loras) {
    if (!state.selectedLoras[lora.lora_id]) {
      state.selectedLoras[lora.lora_id] = {
        enabled: false,
        weight: Number(lora.default_weight || 0.8),
      };
    }
    const current = state.selectedLoras[lora.lora_id];
    const row = document.createElement("div");
    row.className = "lora-item";
    row.innerHTML = `
      <span>▾</span>
      <strong>${lora.name}</strong>
      <input type="range" min="0" max="1.5" step="0.05" value="${current.weight}">
      <span>${Number(current.weight).toFixed(2)}</span>
      <button class="switch ${current.enabled ? "on" : ""}" type="button"></button>
    `;
    const range = row.querySelector("input");
    const value = row.querySelector("span:nth-of-type(2)");
    const toggle = row.querySelector(".switch");
    range.oninput = () => {
      current.weight = Number(range.value);
      value.textContent = current.weight.toFixed(2);
      document.getElementById("loraWeight").value = String(current.weight);
    };
    toggle.onclick = () => {
      current.enabled = !current.enabled;
      toggle.classList.toggle("on", current.enabled);
    };
    root.appendChild(row);
  }
}

function currentLoraStack() {
  return Object.entries(state.selectedLoras)
    .filter(([, item]) => item.enabled)
    .map(([lora_id, item]) => ({ lora_id, enabled: true, weight: item.weight }));
}

async function loadPreview(artifactId) {
  state.previewArtifactId = artifactId;
  const stats = await api(`/api/threed/artifacts/${artifactId}`);
  document.getElementById("meshStats").textContent = JSON.stringify(stats.stats, null, 2);
  const viewer = document.getElementById("viewer");
  viewer.innerHTML = "";
  try {
    const THREE = await import("three");
    const { OrbitControls } = await import("three/addons/controls/OrbitControls.js");
    const { GLTFLoader } = await import("three/addons/loaders/GLTFLoader.js");
    const width = viewer.clientWidth || 640;
    const height = viewer.clientHeight || 460;
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xece7e0);
    const camera = new THREE.PerspectiveCamera(50, width / height, 0.01, 100);
    camera.position.set(1.6, 1.2, 1.8);
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    // プレビュー枠の実寸に合わせて描画する。
    renderer.setSize(width, height);
    viewer.appendChild(renderer.domElement);
    const controls = new OrbitControls(camera, renderer.domElement);
    scene.add(new THREE.AmbientLight(0xffffff, 0.9));
    const light = new THREE.DirectionalLight(0xffffff, 0.8);
    light.position.set(2, 3, 4);
    scene.add(light);
    scene.add(new THREE.GridHelper(4, 8, 0xcfc6bb, 0xddd6cc));
    const loader = new GLTFLoader();
    loader.load(`/api/threed/artifacts/${artifactId}/file`, (gltf) => {
      scene.add(gltf.scene);
    });
    const tick = () => {
      controls.update();
      renderer.render(scene, camera);
      requestAnimationFrame(tick);
    };
    tick();
  } catch (error) {
    viewer.textContent = `3D Viewer を読み込めませんでした: ${error}`;
  }
}

function showImagePreview(resultId) {
  const preview = document.getElementById("preview");
  preview.classList.remove("hidden");
  preview.src = `/api/image/results/${resultId}/file`;
  // 承認や却下の対象は、表示している複数視点の画像にする。
  const view = state.mvViews[resultId];
  state.mvResultId = view ? view.mvResultId : null;
  // 表示中のアセットを一覧でも示す。
  document.querySelectorAll("#previewStrip button").forEach((node) => {
    node.classList.toggle("active", node.dataset.resultId === resultId);
  });
}

async function refreshResults() {
  const excluded = document.getElementById("showExcluded").checked;
  const data = await api(`/api/image/results?excluded=${excluded}`);
  state.results = data.results || [];
  const strip = document.getElementById("previewStrip");
  strip.innerHTML = "";
  for (const item of state.results) {
    const button = document.createElement("button");
    button.type = "button";
    button.draggable = true;
    button.dataset.resultId = item.result_id;
    button.title = "クリックで拡大、ドラッグで参照画像へ";
    button.innerHTML = `<img src="/api/image/results/${item.result_id}/file" alt="result" draggable="false">`;
    button.onclick = () => {
      // 「参照セットへ追加」は、表示中の画像を対象にする。
      state.result = item;
      showImagePreview(item.result_id);
    };
    button.ondragstart = (event) => {
      event.dataTransfer.setData(ASSET_DRAG_TYPE, item.image_path);
      event.dataTransfer.effectAllowed = "copy";
    };
    strip.appendChild(button);
  }
  // アセットの有無に合わせて案内を切り替える。
  const emptyNote = excluded ? "除外した画像はありません。" : "まだ生成結果はありません。";
  document.getElementById("resultNote").textContent = state.results.length
    ? "クリックで拡大、ドラッグで参照画像の枠へ置けます。"
    : emptyNote;
  // 除外や削除で一覧から消えた画像は、操作対象にしない。
  const currentId = state.result && state.result.result_id;
  state.result = state.results.find((item) => item.result_id === currentId) || state.results[0] || null;
  if (state.result) {
    showImagePreview(state.result.result_id);
  } else {
    const preview = document.getElementById("preview");
    preview.classList.add("hidden");
    preview.removeAttribute("src");
  }
  document.getElementById("excludeAssetBtn").textContent = excluded ? "一覧へ戻す" : "一覧から除外";
  document.getElementById("excludeAssetBtn").disabled = !state.result;
  document.getElementById("deleteAssetBtn").disabled = !state.result;
}

// 表示中のアセットを対象にした操作のあと、一覧と参照枠を更新する。
async function changeAsset(path, options, message) {
  const note = document.getElementById("resultNote");
  try {
    const result = await api(path, options);
    state.result = null;
    document.getElementById("resultMeta").textContent = "";
    await refreshResults();
    // 削除で参照が外れた場合に、参照枠と 3D 入力欄へ反映する。
    if (state.characterId) await loadCharacter(state.characterId);
    note.textContent = result.removed_references ? `${message} 参照画像からも外しました。` : message;
  } catch (error) {
    note.textContent = `操作できません: ${error.message || error}`;
  }
}

document.getElementById("showExcluded").onchange = async () => {
  state.result = null;
  await refreshResults();
};

document.getElementById("excludeAssetBtn").onclick = async () => {
  if (!state.result) return;
  const excluded = !document.getElementById("showExcluded").checked;
  await changeAsset(
    `/api/image/results/${state.result.result_id}/exclude`,
    { method: "POST", body: JSON.stringify({ excluded }) },
    excluded ? "一覧から除外しました。" : "一覧へ戻しました。",
  );
};

document.getElementById("deleteAssetBtn").onclick = async () => {
  if (!state.result) return;
  // 元に戻せないので、必ず確認する。
  const confirmed = window.confirm(
    "表示中の画像ファイルを削除します。元に戻せません。\n参照画像に使っている場合は参照からも外れます。",
  );
  if (!confirmed) return;
  await changeAsset(
    `/api/image/results/${state.result.result_id}`,
    { method: "DELETE" },
    "画像を削除しました。",
  );
};

function collectViews() {
  const views = {};
  const mapping = {
    front: "viewFront",
    left: "viewLeft",
    right: "viewRight",
    back: "viewBack",
    three_quarter: "viewThreeQuarter",
    face: "viewFace",
  };
  for (const [key, id] of Object.entries(mapping)) {
    const value = document.getElementById(id).value.trim();
    if (value) views[key] = value;
  }
  return views;
}

function currentGlbArtifact() {
  const artifacts = (state.threedJob && state.threedJob.artifacts) || [];
  return artifacts.find((item) => item.artifact_type === "glb") || artifacts[0] || null;
}

async function refreshBlenderStatus() {
  const status = await api("/api/blender/status");
  document.getElementById("blenderStatus").textContent = JSON.stringify(status, null, 2);
}

async function refreshLogs() {
  const logs = await api("/api/logs");
  document.getElementById("logOut").textContent = JSON.stringify(logs, null, 2);
}

async function renderDownloadList() {
  const setup = await api("/api/setup");
  // 取得可否の判定に使うので、最新のレジストリ状態を保持する。
  state.setupModels = setup.models || [];
  const list = document.getElementById("downloadList");
  const settings = document.getElementById("settingsModels");
  const html = (setup.models || []).map((model) => {
    const gatedLink = model.url
      ? ` <a href="${escapeHtml(model.url)}" target="_blank" rel="noreferrer">Hugging Face のモデルページ</a>`
      : "";
    // gated はトークンだけでは足りず、同じアカウントでの利用条件同意が必要。
    const gatedHint = model.gated
      ? `<div class="muted">gated: トークンと同じ Hugging Face アカウントで利用条件へ同意してください。${gatedLink}</div>`
      : "";
    return `
    <label class="card" style="display:block;margin-bottom:8px">
      <input type="checkbox" class="download-model" value="${escapeHtml(model.id)}" ${model.ready ? "" : "checked"}>
      <strong>${escapeHtml(model.name)}</strong>
      <div class="muted">${model.ready ? "取得済み" : "未取得"} / ${escapeHtml(model.license.name)}</div>
      <div class="muted">${(model.license.notes || []).map((note) => escapeHtml(note)).join(" / ")}</div>
      ${gatedHint}
    </label>
  `;
  }).join("");
  list.innerHTML = html || "<p>登録モデルはありません。</p>";
  settings.innerHTML = html || "<p>登録モデルはありません。</p>";
  updateReferenceStatus();
  return setup;
}

function escapeHtml(value) {
  return String(value || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function envFieldHtml(field, prefix) {
  const inputType = field.secret ? "password" : "text";
  const placeholder = field.secret
    ? (field.set ? "設定済み。変更するときだけ入力" : "未設定")
    : (field.value || "");
  const value = field.secret ? "" : (field.value || "");
  return `
    <label class="field">${escapeHtml(field.label)}
      <input id="${prefix}-${field.key}" data-env-key="${field.key}" type="${inputType}" value="${escapeHtml(value)}" placeholder="${escapeHtml(placeholder)}" autocomplete="off">
    </label>
    <p class="muted">${escapeHtml(field.help)}${field.set ? " / 設定済み" : " / 未設定"}${field.restart_required ? " / 再起動後に反映" : ""}</p>
  `;
}

async function loadEnvSettings() {
  const payload = await api("/api/env");
  state.envFields = payload.fields || [];
  return payload;
}

function renderEnvFields(containerId, firstLaunchOnly) {
  const container = document.getElementById(containerId);
  const fields = (state.envFields || []).filter((field) => !firstLaunchOnly || field.first_launch);
  container.innerHTML = fields.map((field) => envFieldHtml(field, containerId)).join("");
}

function collectEnvValues(containerId) {
  const values = {};
  document.querySelectorAll(`#${containerId} [data-env-key]`).forEach((node) => {
    const key = node.getAttribute("data-env-key");
    const field = (state.envFields || []).find((item) => item.key === key) || {};
    // 秘密欄の空欄は既存値を残す。
    if (field.secret && !node.value) return;
    values[key] = node.value;
  });
  return values;
}

async function saveEnvFrom(containerId, statusId) {
  const values = collectEnvValues(containerId);
  const saved = await api("/api/env", {
    method: "PUT",
    body: JSON.stringify({ values }),
  });
  // 新しい API トークンは直後のリクエストから使う。
  if (values.MODELFORGE_API_TOKEN) {
    state.apiToken = values.MODELFORGE_API_TOKEN;
    sessionStorage.setItem("modelforgeApiToken", values.MODELFORGE_API_TOKEN);
  }
  state.envFields = saved.fields || [];
  const status = document.getElementById(statusId);
  if (status) {
    status.textContent = saved.hf_token_set
      ? "環境変数を保存しました。HF_TOKEN は設定済みです。"
      : "環境変数を保存しました。HF_TOKEN は未設定です。";
  }
  return saved;
}

async function maybeOpenFirstLaunch() {
  const setup = await renderDownloadList();
  await loadEnvSettings();
  renderEnvFields("settingsEnvFields", false);
  const tokenStatus = document.getElementById("downloadHfTokenStatus");
  if (tokenStatus) {
    tokenStatus.textContent = setup.hf_token_set ? "HF_TOKEN は設定済みです。" : "HF_TOKEN は未設定です。";
  }
  if (setup.first_launch) {
    renderEnvFields("firstLaunchEnvFields", true);
    document.getElementById("envModal").classList.add("open");
  }
}

function renderDownloadProgress(job) {
  const ratio = jobProgressRatio(job);
  const filePart = job.file_count
    ? `${job.file_index || 0}/${job.file_count}`
    : "";
  const bytes = job.total_bytes
    ? `${formatBytes(job.downloaded_bytes)} / ${formatBytes(job.total_bytes)}`
    : formatBytes(job.downloaded_bytes);
  const percent = ratio == null ? "" : ` ${Math.round(ratio * 100)}%`;
  const name = job.filename || job.model_id || "";
  const text = [job.status, name, filePart, bytes + percent].filter(Boolean).join(" · ");
  setProgress(
    "downloadProgressBlock",
    "downloadProgressBar",
    "downloadProgressLabel",
    ratio,
    text || job.status,
    ratio == null && job.status === "running",
  );
  document.getElementById("downloadStatus").textContent = text;
}

async function pollDownload(jobId) {
  for (let i = 0; i < 7200; i += 1) {
    const job = await api(`/api/models/downloads/${jobId}`);
    renderDownloadProgress(job);
    if (job.status === "completed" || job.status === "failed") return job;
    await new Promise((resolve) => setTimeout(resolve, 400));
  }
  throw new Error("ダウンロードの待機がタイムアウトしました。");
}

document.querySelectorAll("#topTabs button, #sideNav button").forEach((button) => {
  button.onclick = () => setPage(button.dataset.page);
});

document.getElementById("modePills").onclick = (event) => {
  const button = event.target.closest("[data-mode]");
  if (!button) return;
  document.querySelectorAll("#modePills .pill").forEach((node) => node.classList.remove("active"));
  button.classList.add("active");
  document.getElementById("mode").value = button.dataset.mode;
};

document.querySelectorAll('input[name="enhanceMode"]').forEach((node) => {
  node.onchange = () => {
    document.getElementById("enhanceMode").value = selectedRadio("enhanceMode", "balanced");
  };
});
document.querySelectorAll('input[name="promptFormat"]').forEach((node) => {
  node.onchange = () => {
    document.getElementById("promptFormat").value = selectedRadio("promptFormat", "danbooru");
  };
});

document.getElementById("resolution").onchange = applyResolution;
document.getElementById("checkpointSelect").onchange = () => {
  syncSelectValue("checkpointSelect", "checkpoint");
  saveModelPrefs().catch(() => {});
};
document.getElementById("vaeSelect").onchange = () => {
  syncSelectValue("vaeSelect", "vae");
  saveModelPrefs().catch(() => {});
};
document.getElementById("checkpoint").onchange = () => saveModelPrefs().catch(() => {});
document.getElementById("vae").onchange = () => saveModelPrefs().catch(() => {});
document.getElementById("llmSelect").onchange = () => {
  syncSelectValue("llmSelect", "llmModelPath");
  saveModelPrefs().catch(() => {});
};
document.getElementById("llmModelPath").onchange = () => saveModelPrefs().catch(() => {});
document.getElementById("provider").onchange = () => loadModels().catch(() => {});
document.getElementById("characterSelect").onchange = (event) => loadCharacter(event.target.value);
document.getElementById("openCharacterDetail").onclick = () => setPage("character");
document.getElementById("openLoraPage").onclick = () => setPage("lora");
document.getElementById("refreshRefs").onclick = () => loadCharacter(state.characterId);
document.getElementById("nextBtn").onclick = () => setPage("threed");

document.getElementById("previewTabs").onclick = (event) => {
  const button = event.target.closest("[data-preview]");
  if (!button) return;
  document.querySelectorAll("#previewTabs button").forEach((node) => node.classList.remove("active"));
  button.classList.add("active");
  const meshStats = document.getElementById("meshStats");
  // メッシュ情報タブのときだけ検査結果を出す。
  meshStats.classList.toggle("hidden", button.dataset.preview !== "mesh");
  if (button.dataset.preview === "mesh" && state.previewArtifactId) {
    api(`/api/threed/artifacts/${state.previewArtifactId}`).then((stats) => {
      meshStats.textContent = JSON.stringify(stats.stats, null, 2);
    });
  }
};

document.getElementById("createCharacter").onclick = async () => {
  const name = document.getElementById("characterName").value || "Character";
  const created = await api("/api/characters", {
    method: "POST",
    body: JSON.stringify({ name }),
  });
  state.characterId = created.character_id;
  document.getElementById("characterOut").textContent = JSON.stringify(created, null, 2);
  await loadCharacters();
  await loadCharacter(created.character_id);
};

document.getElementById("saveLock").onclick = async () => {
  if (!state.characterId) return;
  const saved = await api(`/api/characters/${state.characterId}/identity-lock`, {
    method: "POST",
    body: JSON.stringify({
      locks: {
        hair_color: document.getElementById("hairColor").value,
        eye_color: document.getElementById("eyeColor").value,
        outfit: document.getElementById("outfit").value,
      },
    }),
  });
  document.getElementById("characterOut").textContent = JSON.stringify(saved, null, 2);
};

document.getElementById("enhanceBtn").onclick = async () => {
  try {
    setProgress("imageProgressBlock", "imageProgressBar", "imageProgressLabel", null, "プロンプトを強化中", true);
    document.getElementById("enhanceMode").value = selectedRadio("enhanceMode", "balanced");
    document.getElementById("promptFormat").value = selectedRadio("promptFormat", "danbooru");
    syncSelectValue("llmSelect", "llmModelPath");
    await saveModelPrefs();
    const data = await api("/api/prompt/enhance", {
      method: "POST",
      body: JSON.stringify({
        user_input: document.getElementById("userInput").value,
        mode: document.getElementById("enhanceMode").value,
        prompt_format: document.getElementById("promptFormat").value,
        character_id: state.characterId,
        auto_negative: document.getElementById("autoNegative").checked,
        eject_after_use: ejectAfterUse(),
        ...fixedPrompts(),
      }),
    });
    document.getElementById("positive").value = data.composed.positive_prompt;
    if (document.getElementById("autoNegative").checked) {
      document.getElementById("negative").value = data.composed.negative_prompt;
    }
    await refreshGpuStatus();
    setProgress("imageProgressBlock", "imageProgressBar", "imageProgressLabel", 1, "プロンプト強化が完了しました");
  } catch (error) {
    document.getElementById("llmStatus").textContent = String(error);
    setProgress("imageProgressBlock", "imageProgressBar", "imageProgressLabel", 0, String(error));
  }
};

document.getElementById("registerLora").onclick = async () => {
  const registered = await api("/api/loras", {
    method: "POST",
    body: JSON.stringify({
      file_path: document.getElementById("loraPath").value,
      weight: Number(document.getElementById("loraWeight").value || 0.8),
    }),
  });
  document.getElementById("loraOut").textContent = JSON.stringify(registered, null, 2);
  await loadLoras();
};

document.getElementById("scanLora").onclick = async () => {
  const scanned = await api("/api/loras/scan", { method: "POST" });
  document.getElementById("loraOut").textContent = JSON.stringify(scanned, null, 2);
  await loadLoras();
};

document.getElementById("startTrainBtn").onclick = async () => {
  const imagePath = document.getElementById("trainImagePath").value;
  const dataset = await api("/api/datasets", {
    method: "POST",
    body: JSON.stringify({ image_paths: [imagePath] }),
  });
  const job = await api("/api/loras/training", {
    method: "POST",
    body: JSON.stringify({ dataset_id: dataset.dataset_id }),
  });
  state.trainJobId = job.job_id;
  document.getElementById("loraOut").textContent = JSON.stringify(job, null, 2);
  await waitForTrainJob(job.job_id);
};

async function waitForTrainJob(jobId) {
  for (let index = 0; index < 600; index += 1) {
    const job = await api(`/api/loras/training/${jobId}`);
    const ratio = job.status === "completed" ? 1 : statusProgressRatio(job.status);
    setProgress(
      "trainProgressBlock",
      "trainProgressBar",
      "trainProgressLabel",
      ratio,
      job.status,
      ratio == null,
    );
    document.getElementById("loraOut").textContent = JSON.stringify(job, null, 2);
    if (["completed", "failed", "cancelled"].includes(job.status)) return job;
    await new Promise((resolve) => setTimeout(resolve, 400));
  }
  throw new Error("学習の完了待ちがタイムアウトしました。");
}

document.getElementById("cancelTrainBtn").onclick = async () => {
  if (!state.trainJobId) return;
  const job = await api(`/api/loras/training/${state.trainJobId}/cancel`, { method: "POST" });
  document.getElementById("loraOut").textContent = JSON.stringify(job, null, 2);
  setProgress("trainProgressBlock", "trainProgressBar", "trainProgressLabel", null, job.status, true);
};

async function waitForImageJob(jobId) {
  // 完了か失敗が見えるまでジョブ状態を確認する。
  for (let index = 0; index < 600; index += 1) {
    const job = await api(`/api/image/jobs/${jobId}`);
    const ratio = job.status === "completed" ? 1 : jobProgressRatio(job);
    document.getElementById("progress").textContent = job.status;
    setProgress(
      "imageProgressBlock",
      "imageProgressBar",
      "imageProgressLabel",
      job.status === "running" && (ratio == null || ratio <= 0.05) ? null : ratio,
      job.status,
      job.status === "running" || job.status === "cancelling",
    );
    if (["completed", "failed", "cancelled"].includes(job.status)) {
      return job;
    }
    if (job.status === "cancelling") {
      document.getElementById("progress").textContent = "cancelling";
    }
    await new Promise((resolve) => setTimeout(resolve, 300));
  }
  throw new Error("画像生成の完了待ちがタイムアウトしました。");
}

// 強化と生成の両方へ毎回付ける固定指定。
function fixedPrompts() {
  return {
    fixed_positive: document.getElementById("fixedPositive").value,
    fixed_negative: document.getElementById("fixedNegative").value,
  };
}

// 単体生成と複数視点で、同じモデル設定と生成条件を送る。
function imageRequestBody() {
  applyResolution();
  syncSelectValue("checkpointSelect", "checkpoint");
  syncSelectValue("vaeSelect", "vae");
  return {
    provider_id: document.getElementById("provider").value,
    checkpoint: document.getElementById("checkpoint").value || null,
    vae: document.getElementById("vae").value || null,
    positive_prompt: document.getElementById("positive").value,
    negative_prompt: document.getElementById("negative").value,
    width: Number(document.getElementById("width").value),
    height: Number(document.getElementById("height").value),
    steps: Number(document.getElementById("steps").value),
    cfg: Number(document.getElementById("cfg").value),
    seed: Number(document.getElementById("seed").value),
    sampler: document.getElementById("sampler").value,
    character_id: state.characterId,
    lora_stack: currentLoraStack(),
    prompt_format: document.getElementById("promptFormat").value,
    eject_after_use: ejectAfterUse(),
    use_reference: shouldUseReference(),
    reference_scale: Number(document.getElementById("referenceScale").value),
    ...fixedPrompts(),
  };
}

document.getElementById("useReference").onchange = updateReferenceStatus;
document.getElementById("provider").addEventListener("change", updateReferenceStatus);
document.getElementById("referenceScale").oninput = (event) => {
  document.getElementById("referenceScaleValue").textContent = Number(event.target.value).toFixed(2);
};
document.getElementById("getReferenceModelBtn").onclick = async () => {
  await renderDownloadList();
  // 参照用モデルだけを選んだ状態で開く。同意と取得は利用者が操作する。
  document.querySelectorAll("#downloadList .download-model").forEach((node) => {
    node.checked = node.value === "ip-adapter";
  });
  document.getElementById("downloadModal").classList.add("open");
};

document.getElementById("generateBtn").onclick = async () => {
  try {
    const body = imageRequestBody();
    body.user_input = document.getElementById("userInput").value;
    await saveModelPrefs();
    const job = await api("/api/image/jobs", {
      method: "POST",
      body: JSON.stringify(body),
    });
    state.imageJobId = job.job_id;
    const finished = await waitForImageJob(job.job_id);
    if (finished.status !== "completed") {
      throw new Error(finished.error_message || finished.status);
    }
    const listed = await api("/api/image/results");
    const match = (listed.results || []).find((item) => item.job_id === job.job_id);
    const result = match ? await api(`/api/image/results/${match.result_id}`) : finished;
    // 生成した画像が一覧に出るよう、除外表示は解除する。
    document.getElementById("showExcluded").checked = false;
    state.result = result;
    document.getElementById("progress").textContent = finished.status;
    setProgress("imageProgressBlock", "imageProgressBar", "imageProgressLabel", 1, finished.status);
    document.getElementById("resultMeta").textContent = JSON.stringify(result.metadata || {}, null, 2);
    if (result.result_id) showImagePreview(result.result_id);
    await refreshResults();
    await refreshGpuStatus();
  } catch (error) {
    document.getElementById("progress").textContent = String(error);
    setProgress("imageProgressBlock", "imageProgressBar", "imageProgressLabel", 0, String(error));
  }
};

document.getElementById("cancelImageBtn").onclick = async () => {
  if (state.mvRunning) {
    // 生成中の 1 枚は止められないので、次の方向へ進まないようにする。
    state.mvCancel = true;
    document.getElementById("progress").textContent = "生成中の 1 枚が終わったら停止します。";
    return;
  }
  if (!state.imageJobId) return;
  const job = await api(`/api/image/jobs/${state.imageJobId}/cancel`, { method: "POST" });
  document.getElementById("progress").textContent = JSON.stringify(job, null, 2);
  setProgress(
    "imageProgressBlock",
    "imageProgressBar",
    "imageProgressLabel",
    job.status === "cancelled" ? 0 : null,
    job.status,
    job.status !== "cancelled",
  );
};

function viewLabel(viewId) {
  const slot = VIEW_SLOTS.find((item) => item.keys.includes(viewId));
  return slot ? slot.label : viewId;
}

function showMultiviewMessage(text) {
  document.getElementById("progress").textContent = text;
}

// 1 方向を生成して一覧へ出す。承認は待たない。
async function generateCurrentMultiview(body, viewId) {
  const generated = await api(`/api/multiview/sessions/${state.sessionId}/generate?auto=true&view=${viewId}`, {
    method: "POST",
    body: JSON.stringify(body),
  });
  const result = generated.generation || {};
  if (result.result_id) {
    state.mvViews[result.result_id] = {
      mvResultId: generated.result_id,
      viewId: generated.view.view_id,
      imagePath: result.image_path,
      rejected: false,
    };
  }
  // 生成した画像が一覧に出るよう、除外表示は解除する。
  document.getElementById("showExcluded").checked = false;
  state.result = result;
  await refreshResults();
}

// 向き以外の内容は、強化済みの Positive をそのまま使う。
function hasPositivePrompt() {
  if (document.getElementById("positive").value.trim()) return true;
  showMultiviewMessage("先に「プロンプトを強化」を実行するか、Positive Prompt を入力してください。");
  return false;
}

async function createViewSession() {
  const session = await api("/api/multiview/sessions", {
    method: "POST",
    body: JSON.stringify({ character_id: state.characterId }),
  });
  state.sessionId = session.session_id;
  state.sessionCharacterId = state.characterId;
}

// pickViews が返した方向を順に作る。
async function generateViews(pickViews) {
  if (state.mvRunning) return;
  state.mvRunning = true;
  state.mvCancel = false;
  const buttons = [
    ...["multiviewBtn", "generateBtn", "approveNextViewBtn", "reopenViewBtn"].map(
      (id) => document.getElementById(id),
    ),
    ...document.querySelectorAll(".view-btn"),
  ];
  buttons.forEach((button) => { button.disabled = true; });
  try {
    await saveModelPrefs();
    // 全方向を同じ設定と Seed でそろえるため、開始時の内容を使い回す。
    const body = imageRequestBody();
    body.mirror_side = document.getElementById("mirrorSide").checked;
    // キャラクターを選び直したら、その参照を使う新しいセッションにする。
    if (!state.sessionId || state.sessionCharacterId !== state.characterId) await createViewSession();
    const session = await api(`/api/multiview/sessions/${state.sessionId}`);
    const viewIds = pickViews(session);
    if (!viewIds.length) {
      showMultiviewMessage("すべてのビューが生成済みです。");
      return;
    }
    let count = 0;
    for (const viewId of viewIds) {
      if (state.mvCancel) break;
      const text = `${viewLabel(viewId)}を生成中（${count + 1}/${viewIds.length}）`;
      showMultiviewMessage(text);
      setProgress("imageProgressBlock", "imageProgressBar", "imageProgressLabel", count / viewIds.length, text);
      await generateCurrentMultiview(body, viewId);
      count += 1;
    }
    const summary = state.mvCancel && count < viewIds.length
      ? `${count}/${viewIds.length} 枚で停止しました。`
      : `${count} 枚を生成しました。画像を選んで承認するか、「全方向を参照へ追加」を押してください。`;
    showMultiviewMessage(summary);
    setProgress("imageProgressBlock", "imageProgressBar", "imageProgressLabel", count / viewIds.length, summary);
    await refreshGpuStatus();
  } catch (error) {
    showMultiviewMessage(String(error));
    setProgress("imageProgressBlock", "imageProgressBar", "imageProgressLabel", 0, String(error));
  } finally {
    state.mvRunning = false;
    buttons.forEach((button) => { button.disabled = false; });
  }
}

// まだ作っていない方向を、計画の順に返す。
function remainingViews(session) {
  const done = new Set(session.results.map((item) => item.view_id));
  return session.plan.map((view) => view.view_id).filter((viewId) => !done.has(viewId));
}

document.getElementById("multiviewBtn").onclick = async () => {
  if (!hasPositivePrompt()) return;
  // 全部生成は、新しいセッションで全方向を作り直す。
  state.sessionId = null;
  state.mvViews = {};
  state.mvResultId = null;
  await generateViews(remainingViews);
};

document.querySelectorAll(".view-btn").forEach((button) => {
  button.onclick = async () => {
    if (!hasPositivePrompt()) return;
    await generateViews(() => [button.dataset.view]);
  };
});

// 表示中の複数視点の画像を、承認または却下する。
async function reviewCurrentView(approved) {
  if (!state.mvResultId) {
    showMultiviewMessage("複数視点で生成した画像を選んでください。");
    return false;
  }
  try {
    await api(`/api/multiview/results/${state.mvResultId}/approve?approved=${approved}`, { method: "POST" });
    const view = Object.values(state.mvViews).find((item) => item.mvResultId === state.mvResultId);
    if (view) {
      view.rejected = !approved;
      showMultiviewMessage(`${viewLabel(view.viewId)}を${approved ? "承認" : "却下"}しました。`);
    }
    if (state.characterId) await loadCharacter(state.characterId);
    // まとめて追加した参照は、却下したら 3D 入力からも外す。
    const references = (state.character && state.character.reference_images) || [];
    const used = view && references.some((item) => item.approved && item.image_path === view.imagePath);
    if (!approved && used) await saveReference(view.imagePath, view.viewId, false);
    return true;
  } catch (error) {
    showMultiviewMessage(String(error));
    return false;
  }
}

document.getElementById("approveViewBtn").onclick = () => reviewCurrentView(true);

document.getElementById("approveNextViewBtn").onclick = async () => {
  if (await reviewCurrentView(true)) {
    await generateViews((session) => remainingViews(session).slice(0, 1));
  }
};

document.getElementById("rejectViewBtn").onclick = () => reviewCurrentView(false);

document.getElementById("reopenViewBtn").onclick = async () => {
  if (!state.mvResultId || !state.sessionId) {
    showMultiviewMessage("却下した画像を選んでください。");
    return;
  }
  const reopenedId = state.mvResultId;
  try {
    await api(`/api/multiview/results/${reopenedId}/reopen`, { method: "POST" });
  } catch (error) {
    showMultiviewMessage(String(error));
    return;
  }
  // 作り直す方向の記録を外す。元の画像は一覧に残る。
  let reopenedView = null;
  for (const [resultId, view] of Object.entries(state.mvViews)) {
    if (view.mvResultId !== reopenedId) continue;
    reopenedView = view.viewId;
    delete state.mvViews[resultId];
  }
  state.mvResultId = null;
  await generateViews((session) => (reopenedView ? [reopenedView] : remainingViews(session).slice(0, 1)));
};

document.getElementById("approveAllViewsBtn").onclick = async () => {
  // 同じ方向を作り直した場合は、新しい画像を使う。
  const latest = new Map();
  for (const view of Object.values(state.mvViews)) {
    if (!view.rejected && view.imagePath) latest.set(view.viewId, view);
  }
  const views = [...latest.values()];
  if (!views.length) {
    showMultiviewMessage("先に方向を指定して生成するか、「全部生成」を実行してください。");
    return;
  }
  // 名前の入力を方向ごとに繰り返さないよう、先にキャラクターを決める。
  if (!(await ensureCharacter())) return;
  for (const view of views) {
    await saveReference(view.imagePath, view.viewId, true);
  }
};

document.getElementById("approveBtn").onclick = async () => {
  if (!state.result || !state.result.image_path) return;
  // 複数視点の画像はその方向へ、それ以外は正面へ置く。
  const view = state.mvViews[state.result.result_id];
  await saveReference(state.result.image_path, view ? view.viewId : "front", true);
};

document.getElementById("prepare3dBtn").onclick = async () => {
  try {
    const report = await api("/api/threed/inputs/prepare", {
      method: "POST",
      body: JSON.stringify({
        character_id: state.characterId,
        views: collectViews(),
      }),
    });
    document.getElementById("inputReport").textContent = JSON.stringify(report, null, 2);
  } catch (error) {
    document.getElementById("inputReport").textContent = String(error);
  }
};

document.getElementById("generate3dBtn").onclick = async () => {
  try {
    const started = await api("/api/threed/jobs/start", {
      method: "POST",
      body: JSON.stringify({
        character_id: state.characterId,
        provider_id: document.getElementById("threedProvider").value,
        views: collectViews(),
        eject_after_use: ejectAfterUse(),
      }),
    });
    state.threedJob = started;
    let job = started;
    for (let index = 0; index < 600; index += 1) {
      job = await api(`/api/threed/jobs/${started.job_id}`);
      document.getElementById("threedProgress").textContent = job.status;
      const ratio = job.status === "completed" ? 1 : jobProgressRatio(job);
      setProgress(
        "threedProgressBlock",
        "threedProgressBar",
        "threedProgressLabel",
        ratio,
        job.status,
        ratio == null || job.status === "cancelling",
      );
      if (["completed", "failed", "cancelled"].includes(job.status)) break;
      if (job.status === "cancelling") {
        document.getElementById("threedProgress").textContent = "cancelling";
      }
      await new Promise((resolve) => setTimeout(resolve, 300));
    }
    if (job.status !== "completed") {
      throw new Error(job.error_message || job.status);
    }
    state.threedJob = job;
    document.getElementById("threedProgress").textContent = JSON.stringify({
      job_id: job.job_id,
      status: job.status,
      review_status: job.review_status,
      progress: job.progress,
    }, null, 2);
    setProgress("threedProgressBlock", "threedProgressBar", "threedProgressLabel", 1, job.status);
    document.getElementById("threedNote").textContent = "3Dモデルの生成が完了しました！";
    const glb = currentGlbArtifact();
    if (glb) await loadPreview(glb.artifact_id);
    await refreshGpuStatus();
  } catch (error) {
    document.getElementById("threedProgress").textContent = String(error);
    setProgress("threedProgressBlock", "threedProgressBar", "threedProgressLabel", 0, String(error));
  }
};

document.getElementById("cancel3dBtn").onclick = async () => {
  if (!state.threedJob) return;
  const job = await api(`/api/threed/jobs/${state.threedJob.job_id}/cancel`, { method: "POST" });
  document.getElementById("threedProgress").textContent = JSON.stringify(job, null, 2);
  setProgress(
    "threedProgressBlock",
    "threedProgressBar",
    "threedProgressLabel",
    job.status === "cancelled" ? 0 : jobProgressRatio(job),
    job.status,
    job.status !== "cancelled",
  );
};

document.getElementById("approve3dBtn").onclick = async () => {
  if (!state.threedJob) return;
  state.threedJob = await api(`/api/threed/jobs/${state.threedJob.job_id}/review`, {
    method: "POST",
    body: JSON.stringify({ action: "approve" }),
  });
};

document.getElementById("reject3dBtn").onclick = async () => {
  if (!state.threedJob) return;
  state.threedJob = await api(`/api/threed/jobs/${state.threedJob.job_id}/review`, {
    method: "POST",
    body: JSON.stringify({ action: "reject" }),
  });
};

document.getElementById("regen3dBtn").onclick = async () => {
  if (!state.threedJob) return;
  state.threedJob = await api(`/api/threed/jobs/${state.threedJob.job_id}/retry`, { method: "POST" });
  const glb = currentGlbArtifact();
  if (glb) await loadPreview(glb.artifact_id);
};

async function exportCurrent(format) {
  const artifact = currentGlbArtifact();
  if (!artifact) return;
  const exported = await api("/api/threed/export", {
    method: "POST",
    body: JSON.stringify({ artifact_id: artifact.artifact_id, format }),
  });
  document.getElementById("meshStats").textContent = JSON.stringify(exported, null, 2);
}

document.getElementById("exportBtn").onclick = async () => {
  try {
    await exportCurrent(document.getElementById("exportFormat").value);
  } catch (error) {
    document.getElementById("meshStats").textContent = String(error);
  }
};
document.getElementById("exportFbxBtn").onclick = () => exportCurrent("fbx");
document.getElementById("exportGlbBtn").onclick = () => exportCurrent("glb");

document.getElementById("openBlenderBtn").onclick = async () => {
  try {
    const artifacts = (state.threedJob && state.threedJob.artifacts) || [];
    const target = artifacts.find((item) => item.artifact_type === "fbx") || currentGlbArtifact();
    if (!target) return;
    const opened = await api("/api/blender/open", {
      method: "POST",
      body: JSON.stringify({ artifact_id: target.artifact_id, gui: true }),
    });
    state.blenderProjectId = opened.project_id;
    document.getElementById("blenderOut").textContent = JSON.stringify(opened, null, 2);
    setPage("blender");
  } catch (error) {
    document.getElementById("blenderOut").textContent = String(error);
  }
};

document.getElementById("saveBlenderPath").onclick = async () => {
  const status = await api("/api/blender/path", {
    method: "POST",
    body: JSON.stringify({ executable: document.getElementById("blenderPath").value }),
  });
  document.getElementById("blenderStatus").textContent = JSON.stringify(status, null, 2);
};

document.getElementById("reimportBtn").onclick = async () => {
  const artifact = currentGlbArtifact();
  const imported = await api("/api/blender/import", {
    method: "POST",
    body: JSON.stringify({
      file_path: document.getElementById("reimportPath").value,
      character_id: state.characterId,
      source_artifact_id: artifact ? artifact.artifact_id : null,
      generation_job_id: state.threedJob ? state.threedJob.job_id : null,
    }),
  });
  document.getElementById("blenderOut").textContent = JSON.stringify(imported, null, 2);
};

document.getElementById("backupBlendBtn").onclick = async () => {
  if (!state.blenderProjectId) return;
  const backup = await api(`/api/blender/projects/${state.blenderProjectId}/backup`, {
    method: "POST",
  });
  document.getElementById("blenderOut").textContent = JSON.stringify(backup, null, 2);
};

document.getElementById("refreshGpuBtn").onclick = () => refreshGpuStatus();
document.getElementById("refreshEngineBtn").onclick = () => refreshEngineStatus(true).catch((error) => {
  document.getElementById("engineInstallStatus").textContent = String(error);
});
// 導入は同時に 1 件だけなので、どちらのキャンセルボタンも同じ要求を送る。
async function cancelEngineInstall(statusNode) {
  try {
    const result = await api("/api/engines/install/cancel", { method: "POST" });
    // 停止できたかは導入の応答で確定するので、ここでは要求だけを伝える。
    statusNode.textContent = result.cancel_requested
      ? "キャンセルを要求しました。停止を確認しています。"
      : "実行中の導入はありません。";
  } catch (error) {
    statusNode.textContent = String(error);
  }
}
document.getElementById("cancelEngineBtn").onclick = () =>
  cancelEngineInstall(document.getElementById("engineInstallStatus"));
document.getElementById("cancelHunyuanBtn").onclick = () =>
  cancelEngineInstall(document.getElementById("hunyuanInstallStatus"));

document.getElementById("installHunyuanBtn").onclick = async () => {
  const statusNode = document.getElementById("hunyuanInstallStatus");
  // ライセンスへの同意が無ければ、何も取得しない。
  if (!document.getElementById("acceptHunyuanInstall").checked) {
    statusNode.textContent = "導入に同意してください。";
    return;
  }
  statusNode.textContent = "3D 生成エンジンを導入しています。数 GB の取得があるので時間がかかります。";
  try {
    const result = await api("/api/engines/install", {
      method: "POST",
      body: JSON.stringify({ consent: true, llama: false, diffusers: false, hunyuan: true }),
    });
    document.getElementById("engineStatus").textContent = JSON.stringify(result.status || result, null, 2);
    statusNode.textContent = "3D 生成エンジンを導入しました。3D 生成画面で生成できます。";
  } catch (error) {
    statusNode.textContent = String(error);
    refreshEngineStatus().catch(() => {});
  }
};

document.getElementById("installEngineBtn").onclick = async () => {
  const statusNode = document.getElementById("engineInstallStatus");
  if (!document.getElementById("acceptEngineInstall").checked) {
    statusNode.textContent = "導入に同意してください。";
    return;
  }
  statusNode.textContent = "ローカル推論エンジンを導入しています。完了まで操作を続けられます。";
  try {
    const result = await api("/api/engines/install", {
      method: "POST",
      body: JSON.stringify({ consent: true, llama: true, diffusers: true }),
    });
    document.getElementById("engineStatus").textContent = JSON.stringify(result.status || result, null, 2);
    statusNode.textContent = "ローカル推論エンジンを導入しました。";
    await refreshLlmStatus();
  } catch (error) {
    statusNode.textContent = String(error);
    // 部分的に更新された場合があるので、状態を取り直す。
    refreshEngineStatus().catch(() => {});
  }
};
document.getElementById("ejectGpuBtn").onclick = async () => {
  const result = await api("/api/gpu/eject", { method: "POST" });
  document.getElementById("gpuStatus").textContent = JSON.stringify(result, null, 2);
  await refreshGpuStatus();
};
document.getElementById("refreshLogs").onclick = () => refreshLogs();
document.getElementById("openDownloadBtn").onclick = async () => {
  const setup = await renderDownloadList();
  await loadEnvSettings();
  const tokenStatus = document.getElementById("downloadHfTokenStatus");
  tokenStatus.textContent = setup.hf_token_set ? "HF_TOKEN は設定済みです。" : "HF_TOKEN は未設定です。";
  document.getElementById("downloadModal").classList.add("open");
};

document.getElementById("saveEnvBtn").onclick = async () => {
  try {
    await saveEnvFrom("settingsEnvFields", "envStatus");
    renderEnvFields("settingsEnvFields", false);
  } catch (error) {
    document.getElementById("envStatus").textContent = String(error);
  }
};

document.getElementById("saveFirstLaunchEnvBtn").onclick = async () => {
  try {
    await saveEnvFrom("firstLaunchEnvFields", "firstLaunchEnvStatus");
    document.getElementById("envModal").classList.remove("open");
    document.getElementById("downloadModal").classList.add("open");
  } catch (error) {
    document.getElementById("firstLaunchEnvStatus").textContent = String(error);
  }
};

document.getElementById("skipFirstLaunchEnvBtn").onclick = async () => {
  document.getElementById("envModal").classList.remove("open");
  document.getElementById("downloadModal").classList.add("open");
};

document.getElementById("skipDownloadBtn").onclick = async () => {
  await api("/api/setup/complete", {
    method: "POST",
    body: JSON.stringify({ skipped_download: true }),
  });
  document.getElementById("downloadModal").classList.remove("open");
};

document.getElementById("startDownloadBtn").onclick = async () => {
  if (!document.getElementById("acceptLicense").checked) {
    document.getElementById("downloadStatus").textContent = "ライセンス確認に同意してください。";
    return;
  }
  const typedToken = document.getElementById("downloadHfToken").value.trim();
  if (typedToken) {
    await api("/api/env", {
      method: "PUT",
      body: JSON.stringify({ values: { HF_TOKEN: typedToken } }),
    });
    document.getElementById("downloadHfToken").value = "";
    document.getElementById("downloadHfTokenStatus").textContent = "HF_TOKEN は設定済みです。";
  }
  const selected = [...document.querySelectorAll("#downloadList .download-model:checked")].map((node) => node.value);
  if (!selected.length) {
    document.getElementById("downloadStatus").textContent = "取得するモデルを選んでください。";
    return;
  }
  const allowDisabled = document.getElementById("allowDisabled").checked;
  const blocked = (state.setupModels || []).filter(
    (model) => selected.includes(model.id) && model.enabled === false,
  );
  // 無効モデルを選んだまま許可が無ければ、API を呼ぶ前に止める。
  if (blocked.length && !allowDisabled) {
    document.getElementById("downloadStatus").textContent =
      "無効な登録モデルを取得するには、「enabled: false の登録モデル取得を許可します」にチェックしてください。";
    return;
  }
  try {
    setProgress("downloadProgressBlock", "downloadProgressBar", "downloadProgressLabel", 0, "開始しています", true);
    for (const modelId of selected) {
      const job = await api(`/api/models/${modelId}/download`, {
        method: "POST",
        body: JSON.stringify({
          accept_license: true,
          allow_disabled: allowDisabled,
        }),
      });
      const finished = await pollDownload(job.job_id);
      if (finished.status !== "completed") {
        throw new Error(finished.error || "download failed");
      }
    }
    await api("/api/setup/complete", {
      method: "POST",
      body: JSON.stringify({ skipped_download: false }),
    });
    await renderDownloadList();
    setProgress("downloadProgressBlock", "downloadProgressBar", "downloadProgressLabel", 1, "取得が完了しました");
    document.getElementById("downloadStatus").textContent = "取得が完了しました。";
  } catch (error) {
    document.getElementById("downloadStatus").textContent = String(error);
    setProgress("downloadProgressBlock", "downloadProgressBar", "downloadProgressLabel", 0, String(error));
  }
};

applyResolution();
renderReferences([]);
Promise.all([
  refreshGpuStatus(),
  refreshEngineStatus(),
  refreshLlmStatus(),
  loadCharacters(),
  loadModels(),
  loadLoras(),
  refreshResults(),
  refreshBlenderStatus(),
  maybeOpenFirstLaunch(),
]).catch((error) => {
  document.getElementById("gpuName").textContent = String(error);
});
