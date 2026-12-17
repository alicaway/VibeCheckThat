// VibeCheckThat: runs ai_text_detector.onnx in the browser.
// Preprocessing mirrors ai_text_transformer.ipynb exactly: the default Keras
// TextVectorization (standardize="lower_and_strip_punctuation", split="whitespace",
// max_tokens=20000, output_sequence_length=512) -> int64 token ids.

let MAX_LEN = 512;    // overwritten by "max_len" in vocab.json
const MIN_WORDS = 50; // the notebook dropped training texts shorter than this
const THRESHOLD = 0.5; // the notebook predicts AI when P(AI) > 0.5
const MODEL_URL = "ai_text_detector.onnx";
const VOCAB_URL = "vocab.json";

let session = null;
let vocabIndex = null; // Map token -> id

const $ = (id) => document.getElementById(id);

// Keras "lower_and_strip_punctuation": Unicode lowercase, then delete only ASCII
// punctuation [!"#$%&()\*\+,-\./:;<=>?@\[\\\]^_`{|}~'].
// Non-ASCII characters are kept: the vocabulary has tokens such as "don’t" and "bogotá".
const STRIP_RE = /[!"#$%&()*+,\-./:;<=>?@[\\\]^_`{|}~']/g;
// TensorFlow splits on ASCII whitespace only, so a non-breaking space stays inside a token.
const SPLIT_RE = /[ \t\n\r\v\f]+/;

function tokenize(text) {
  const std = String(text).toLowerCase().replace(STRIP_RE, "");
  return std.split(SPLIT_RE).filter(Boolean);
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
    const vocabRes = await fetch(VOCAB_URL);
    if (!vocabRes.ok) throw new Error(`Could not load ${VOCAB_URL} (HTTP ${vocabRes.status}).`);
    // The notebook saves {"max_len": 512, "vocab": ["", "[UNK]", "the", ...]}; a bare list also works.
    const data = await vocabRes.json();
    const vocab = Array.isArray(data) ? data : data.vocab;
    if (!Array.isArray(vocab)) throw new Error(`${VOCAB_URL} has no "vocab" list.`);
    if (data.max_len) MAX_LEN = data.max_len;
    $("max-len").textContent = MAX_LEN;
    vocabIndex = new Map();
    vocab.forEach((tok, i) => { if (i >= 2) vocabIndex.set(tok, i); });

    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    session = await ort.InferenceSession.create(MODEL_URL, { executionProviders: ["wasm"] });

    $("thr-mark").style.left = `${THRESHOLD * 100}%`;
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
  const isAI = pAI > THRESHOLD;
  const conf = isAI ? pAI : 1 - pAI;
  const v = $("verdict");
  v.textContent = isAI ? "Likely AI-generated" : "Likely human-written";
  v.className = isAI ? "ai" : "human";

  const fill = $("fill");
  fill.style.width = `${(pAI * 100).toFixed(1)}%`;
  fill.style.background = isAI ? "var(--ai)" : "var(--human)";

  $("detail").textContent =
    `P(AI) = ${(pAI * 100).toFixed(1)}% · decision threshold ${(THRESHOLD * 100).toFixed(0)}% · ` +
    `${(conf * 100).toFixed(1)}% confidence · ${used} of ${nTokens} words used` +
    (unk ? ` · ${unk} not in vocabulary` : "");

  const warn = $("warn");
  if (nTokens < MIN_WORDS) {
    warn.textContent = `Only ${nTokens} words. The model was trained on essays of ${MIN_WORDS}+ words, so short inputs are unreliable.`;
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
