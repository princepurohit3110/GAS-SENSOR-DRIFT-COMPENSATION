import { apiClient } from "../core/apiClient.js";
import { chartRegistry, renderBeforeAfterBars } from "../core/chartFactory.js";
import {
  PALETTE,
  buildBatchLabels,
  byId,
  formatSigned,
  renderConfusionHeatmap,
  renderTable,
  signedGainClass,
} from "../core/dom.js";

export async function renderCompensation() {
  const comp = await apiClient.get("/api/compensation");
  byId("best-method").textContent = comp.best_method_label;
  byId("best-method-note").textContent =
    `Chosen by highest average accuracy on batches 2-10 with ${comp.selected_model}. ` +
    `Average ${comp.avg_before}% → ${comp.avg_after}%.`;
  byId("best-gain").textContent = `${formatSigned(comp.improvement)} pp`;

  chartRegistry.render("methodChart", {
    type: "line",
    data: {
      labels: buildBatchLabels(),
      datasets: comp.methods.map((method, idx) => ({
        label: method.label,
        data: method.per_batch,
        borderColor: PALETTE[idx],
        backgroundColor: PALETTE[idx],
        tension: 0.25,
        pointRadius: 3,
        borderDash: method.method === "none" ? [6, 4] : [],
      })),
    },
    options: { scales: { y: { title: { display: true, text: "Accuracy (%)" } } } },
  });

  renderTable(
    "method-table",
    comp.methods.map((method) => [
      method.method === comp.best_method ? `<b>${method.label}</b> ★` : method.label,
      `${method.avg_selected}%`,
      `${method.avg_all["Random Forest"]}%`,
      `${method.avg_all.SVM}%`,
      `${method.avg_all.XGBoost}%`,
    ])
  );

  renderBeforeAfterBars("baChart", comp.before_after);

  const crossRows = comp.before_after.slice(1);
  chartRegistry.render("gainChart", {
    type: "bar",
    data: {
      labels: crossRows.map((row) => `Batch ${row.batch}`),
      datasets: [
        {
          label: "Accuracy gain (pp)",
          data: crossRows.map((row) => row.improvement),
          backgroundColor: crossRows.map((row) => (row.improvement >= 0 ? "#059669" : "#dc2626")),
          borderRadius: 5,
        },
      ],
    },
    options: { plugins: { legend: { display: false } } },
  });

  renderTable(
    "ba-table",
    comp.before_after.map((row) => [
      `Batch ${row.batch}${row.batch === 1 ? " (hold-out)" : ""}`,
      `${row.acc_before}%`,
      `${row.acc_after}%`,
      `${formatSigned(row.improvement)} pp`,
      `${row.f1_before}%`,
      `${row.f1_after}%`,
    ]),
    signedGainClass
  );

  const metricDefs = [
    ["accuracy", "Accuracy"],
    ["precision", "Precision"],
    ["recall", "Recall"],
    ["f1", "F1-score"],
  ];
  chartRegistry.render("prfChart", {
    type: "bar",
    data: {
      labels: metricDefs.map(([, label]) => label),
      datasets: [
        {
          label: "Before",
          data: metricDefs.map(([key]) => comp.prf.before[key]),
          backgroundColor: "#f87171",
          borderRadius: 6,
        },
        {
          label: "After",
          data: metricDefs.map(([key]) => comp.prf.after[key]),
          backgroundColor: "#059669",
          borderRadius: 6,
        },
      ],
    },
    options: { scales: { y: { min: 0, max: 100 } } },
  });

  renderTable(
    "gas-table",
    comp.per_gas.map((row) => [
      row.gas,
      `${row.recall_before}%`,
      `${row.recall_after}%`,
      `${row.f1_before}%`,
      `${row.f1_after}%`,
    ])
  );

  const modelNames = Object.keys(comp.all_models);
  const meanCrossBatch = (series) =>
    Number((series.slice(1).reduce((acc, v) => acc + v, 0) / 9).toFixed(2));
  chartRegistry.render("allModelsChart", {
    type: "bar",
    data: {
      labels: modelNames,
      datasets: [
        {
          label: "Before",
          data: modelNames.map((name) => meanCrossBatch(comp.all_models[name].before)),
          backgroundColor: "#f87171",
          borderRadius: 6,
        },
        {
          label: "After",
          data: modelNames.map((name) => meanCrossBatch(comp.all_models[name].after)),
          backgroundColor: "#059669",
          borderRadius: 6,
        },
      ],
    },
    options: { scales: { y: { min: 0, max: 100 } } },
  });

  renderConfusionHeatmap("cm-before", comp.labels, comp.confusion_before);
  renderConfusionHeatmap("cm-after", comp.labels, comp.confusion_after);
}
