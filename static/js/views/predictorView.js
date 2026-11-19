import { apiClient } from "../core/apiClient.js";
import { byId } from "../core/dom.js";

let activeGroundTruthGas = null;

export function initializePredictorForm() {
  byId("sensor-inputs").innerHTML = Array.from(
    { length: 128 },
    (_, idx) =>
      `<div class="sensor-field"><label for="sensor-${idx + 1}">Sensor ${idx + 1}</label>` +
      `<input type="number" step="any" id="sensor-${idx + 1}"></div>`
  ).join("");

  byId("batch-select").innerHTML =
    '<option value="">No compensation</option>' +
    Array.from({ length: 10 }, (_, idx) => `<option value="${idx + 1}">Batch ${idx + 1}</option>`).join("");
}

export function clearPredictorForm() {
  for (let idx = 1; idx <= 128; idx += 1) {
    byId(`sensor-${idx}`).value = "";
  }
  activeGroundTruthGas = null;
  byId("true-label").textContent = "";
  byId("predict-error").textContent = "";
}

export async function loadRandomSample() {
  const batchSelect = byId("batch-select");
  let batchId = batchSelect.value;
  if (!batchId) {
    batchId = String(2 + Math.floor(Math.random() * 9));
    batchSelect.value = batchId;
  }

  const response = await fetch(`/api/sample?batch=${encodeURIComponent(batchId)}`);
  const sample = await response.json();
  if (!response.ok) {
    byId("predict-error").textContent = sample.error || "Unable to load sample";
    return;
  }

  sample.sensors.forEach((value, idx) => {
    byId(`sensor-${idx + 1}`).value = value;
  });

  activeGroundTruthGas = sample.true_gas;
  byId("predict-error").textContent = "";
  byId("true-label").textContent = `Real sample from Batch ${sample.batch}. True gas: ${sample.true_gas}.`;
}

export async function runPrediction() {
  const errorEl = byId("predict-error");
  errorEl.textContent = "";

  const readings = [];
  for (let idx = 1; idx <= 128; idx += 1) {
    const rawValue = byId(`sensor-${idx}`).value;
    if (rawValue === "") {
      errorEl.textContent = `Sensor ${idx} is empty. Use "Load real sample" or fill all 128 values.`;
      return;
    }
    readings.push(Number.parseFloat(rawValue));
  }

  let result;
  try {
    result = await apiClient.post("/api/predict", {
      sensors: readings,
      batch: byId("batch-select").value || null,
    });
  } catch (err) {
    errorEl.textContent = err.message || "Prediction failed";
    return;
  }

  byId("prediction-icon").textContent = result.prediction[0];
  byId("prediction-gas").textContent = result.prediction;
  byId("prediction-model").textContent = `${result.model} | ${result.compensation}`;
  byId("prediction-confidence").textContent =
    result.confidence === null ? "N/A" : `${result.confidence}%`;

  const raw = result.uncompensated;
  byId("prediction-raw").textContent =
    `${raw.gas}${raw.confidence === null ? "" : ` (${raw.confidence}%)`}`;

  const probs = result.probabilities || {};
  byId("prob-bars").innerHTML = Object.entries(probs)
    .sort(([, a], [, b]) => b - a)
    .map(
      ([gasName, prob]) =>
        `<div class="prob-item"><span>${gasName}</span><i style="width:${Math.max(prob, 1)}%"></i><span>${prob}%</span></div>`
    )
    .join("");

  if (activeGroundTruthGas) {
    const isMatch = activeGroundTruthGas === result.prediction;
    const labelEl = byId("true-label");
    const prefix = labelEl.textContent.split(" True gas:")[0];
    labelEl.innerHTML =
      `${prefix} True gas: <b>${activeGroundTruthGas}</b> ` +
      `(<span class="${isMatch ? "pos" : "neg"}">${isMatch ? "correct" : "incorrect"}</span>)`;
  }
}
