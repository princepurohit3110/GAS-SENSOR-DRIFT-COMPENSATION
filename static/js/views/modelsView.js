import { apiClient } from "../core/apiClient.js";
import { chartRegistry } from "../core/chartFactory.js";
import {
  PALETTE,
  byId,
  formatSigned,
  renderConfusionHeatmap,
  renderTable,
  signedGainClass,
} from "../core/dom.js";

const MODEL_DOM_PREFIX = {
  "Random Forest": "rf",
  SVM: "svm",
  XGBoost: "xgb",
};

const MODEL_ORDER = ["Random Forest", "SVM", "XGBoost"];

export async function refreshConfusionMatrix() {
  const modelName = byId("confusion-select").value;
  const data = await apiClient.get(`/api/confusion/${encodeURIComponent(modelName)}`);
  renderConfusionHeatmap("confusion-container", data.labels, data.matrix);
}

export async function renderClassification() {
  const data = await apiClient.get("/api/models");
  Object.entries(MODEL_DOM_PREFIX).forEach(([modelName, prefix]) => {
    byId(`${prefix}-accuracy`).textContent = `${data.metrics[modelName].accuracy}%`;
    byId(`${prefix}-f1`).textContent = `${data.metrics[modelName].f1}%`;
  });

  const modelNames = Object.keys(data.metrics);
  const metricKeys = ["accuracy", "precision", "recall", "f1"];
  chartRegistry.render("modelChart", {
    type: "bar",
    data: {
      labels: modelNames,
      datasets: metricKeys.map((key, idx) => ({
        label: key === "f1" ? "Macro F1" : key[0].toUpperCase() + key.slice(1),
        data: modelNames.map((name) => data.metrics[name][key]),
        backgroundColor: PALETTE[idx],
        borderRadius: 6,
      })),
    },
    options: { scales: { y: { min: 80, max: 100 } } },
  });

  await refreshConfusionMatrix();
}

export async function renderSelection() {
  const data = await apiClient.get("/api/models");
  renderTable(
    "model-table",
    data.selection.map((row) => [
      `<b>${row.model}</b>${row.model === data.selected_model ? " ★" : ""}`,
      `${row.baseline}%`,
      `${row.avg_cross}%`,
      `${formatSigned(row.change)} pp`,
      `${row.worst}%`,
    ]),
    signedGainClass
  );

  chartRegistry.render("selectionChart", {
    type: "bar",
    data: {
      labels: data.selection.map((row) => row.model),
      datasets: [
        {
          label: "Batch 1 accuracy",
          data: data.selection.map((row) => row.baseline),
          backgroundColor: "#6366f1",
          borderRadius: 6,
        },
        {
          label: "Avg cross-batch accuracy",
          data: data.selection.map((row) => row.avg_cross),
          backgroundColor: "#f59e0b",
          borderRadius: 6,
        },
      ],
    },
    options: { scales: { y: { min: 0, max: 100 } } },
  });
}

export async function renderCrossBatch() {
  const rows = await apiClient.get("/api/cross-batch");
  renderTable(
    "batch-table",
    rows.map((row) => [
      `Batch ${row.batch}`,
      ...MODEL_ORDER.map((m) => `${row[m]}%`),
      ...MODEL_ORDER.map((m) => `${formatSigned(row[`${m}_change`])} pp`),
    ]),
    signedGainClass
  );

  chartRegistry.render("batchChart", {
    type: "line",
    data: {
      labels: rows.map((row) => `Batch ${row.batch}`),
      datasets: MODEL_ORDER.map((modelName, idx) => ({
        label: modelName,
        data: rows.map((row) => row[modelName]),
        borderColor: PALETTE[idx],
        backgroundColor: PALETTE[idx],
        tension: 0.3,
        pointRadius: 4,
      })),
    },
    options: {
      scales: {
        y: { min: 0, max: 100, title: { display: true, text: "Accuracy (%)" } },
      },
    },
  });

  chartRegistry.render("degradeChart", {
    type: "bar",
    data: {
      labels: rows.map((row) => `Batch ${row.batch}`),
      datasets: MODEL_ORDER.map((modelName, idx) => ({
        label: modelName,
        data: rows.map((row) => row[`${modelName}_change`]),
        backgroundColor: PALETTE[idx],
      })),
    },
    options: {
      scales: { y: { title: { display: true, text: "Change vs Batch 1 (pp)" } } },
    },
  });
}
