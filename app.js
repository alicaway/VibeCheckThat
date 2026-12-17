// VibeCheckThat: runs ai_text_detector.onnx in the browser.
// Preprocessing mirrors the training notebook exactly:
//   clean_text() -> Keras TextVectorization(standardize="lower_and_strip_punctuation",
//   output_sequence_length=256, max_tokens=20000) -> int64 token ids.

const MAX_LEN = 256;
const MIN_WORDS = 20; // the model was trained only on texts with >= 20 words
const MODEL_URL = "ai_text_detector.onnx";
const VOCAB_URL = "vocab.json";
const CONFIG_URL = "config.json";

let session = null;
let vocabIndex = null; // Map token -> id
let threshold = 0.5;

const $ = (id) => document.getElementById(id);

// Same as clean_text() in the notebook.
function cleanText(t) {
  return String(t)
    .replace(/\r/g, " ")
    .replace(/\n/g, " ")
    .replace(/[^\x20-\x7E]/g, " ") // drop non-printable / non-ASCII chars
    .replace(/\s+/g, " ")
    .trim();
}

// Keras "lower_and_strip_punctuation": lowercase, then delete
// [!"#$%&()\*\+,-\./:;<=>?@\[\\\]^_`{|}~'] then split on whitespace.
const STRIP_RE = /[!"#$%&()*+,\-./:;<=>?@[\\\]^_`{|}~']/g;

function tokenize(text) {
  const std = cleanText(text).toLowerCase().replace(STRIP_RE, "");
  return std.split(/\s+/).filter(Boolean);
}

function encode(text) {
  const ids = new BigInt64Array(MAX_LEN); // zeros = padding
  const toks = tokenize(text);
  let unk = 0;
  const n = Math.min(toks.length, MAX_LEN);
  for (let i = 0; i < n; i++) {
    const id = vocabIndex.get(toks[i]);
    if (id === undefined) unk++;
    ids[i] = BigInt(id === undefined ? 1 : id); // 1 = [UNK]
  }
  return { ids, nTokens: toks.length, used: n, unk };
}

async function loadAll() {
  try {
    const [vocabRes, cfgRes] = await Promise.all([fetch(VOCAB_URL), fetch(CONFIG_URL).catch(() => null)]);
    if (!vocabRes.ok) throw new Error(`Could not load ${VOCAB_URL} (HTTP ${vocabRes.status}).`);
    const vocab = await vocabRes.json(); // ["", "[UNK]", "the", ...]
    vocabIndex = new Map();
    vocab.forEach((tok, i) => { if (i >= 2) vocabIndex.set(tok, i); });

    if (cfgRes && cfgRes.ok) {
      const cfg = await cfgRes.json();
      if (typeof cfg.threshold === "number") threshold = cfg.threshold;
    }

    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    session = await ort.InferenceSession.create(MODEL_URL, { executionProviders: ["wasm"] });

    $("thr-mark").style.left = `${threshold * 100}%`;
    $("check").disabled = false;
    $("check").textContent = "Check";
  } catch (e) {
    showError(`Model failed to load: ${e.message}`);
    $("check").textContent = "Unavailable";
  }
}

async function check() {
  const text = $("text").value;
  if (!text.trim()) return;
  $("error").hidden = true;
  $("check").disabled = true;
  $("check").textContent = "Checking…";
  try {
    const { ids, nTokens, used, unk } = encode(text);
    const input = new ort.Tensor("int64", ids, [1, MAX_LEN]);
    const out = await session.run({ [session.inputNames[0]]: input });
    const pAI = out[session.outputNames[0]].data[0];
    showResult(pAI, nTokens, used, unk);
  } catch (e) {
    showError(`Prediction failed: ${e.message}`);
  } finally {
    $("check").disabled = false;
    $("check").textContent = "Check";
  }
}

function showResult(pAI, nTokens, used, unk) {
  const isAI = pAI >= threshold;
  const conf = isAI ? pAI : 1 - pAI;
  const v = $("verdict");
  v.textContent = isAI ? "Likely AI-generated" : "Likely human-written";
  v.className = isAI ? "ai" : "human";

  const fill = $("fill");
  fill.style.width = `${(pAI * 100).toFixed(1)}%`;
  fill.style.background = isAI ? "var(--ai)" : "var(--human)";

  $("detail").textContent =
    `P(AI) = ${(pAI * 100).toFixed(1)}% · decision threshold ${(threshold * 100).toFixed(0)}% · ` +
    `${(conf * 100).toFixed(1)}% confidence · ${used} of ${nTokens} words used` +
    (unk ? ` · ${unk} not in vocabulary` : "");

  const warn = $("warn");
  if (nTokens < MIN_WORDS) {
    warn.textContent = `Only ${nTokens} words. The model was trained on texts of 20+ words, so short inputs are unreliable.`;
    warn.hidden = false;
  } else {
    warn.hidden = true;
  }
  $("result").hidden = false;
}

function showError(msg) {
  const e = $("error");
  e.textContent = msg;
  e.hidden = false;
}

function updateCount() {
  const n = tokenize($("text").value).length;
  $("count").textContent = `${n} word${n === 1 ? "" : "s"}`;
}

$("check").addEventListener("click", check);
$("clear").addEventListener("click", () => {
  $("text").value = "";
  $("result").hidden = true;
  updateCount();
  $("text").focus();
});
$("text").addEventListener("input", updateCount);
$("text").addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && !$("check").disabled) check();
});

loadAll();
