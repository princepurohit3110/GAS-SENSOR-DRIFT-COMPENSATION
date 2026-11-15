import { apiClient } from "../core/apiClient.js";
import { chartRegistry, renderBeforeAfterBars } from "../core/chartFactory.js";
import { PALETTE, byId, formatNumber, formatSigned } from "../core/dom.js";

const WORKFLOW_STEPS = [
  ["Dataset", "UCI Gas Sensor Array Drift, 10 batches"],
  ["Preprocessing", "Validation, cleaning, scaling"],
  ["Classification", "RF / SVM / XGBoost trained on Batch 1"],
  ["Model selection", "Best average cross-batch accuracy"],
  ["Drift detection", "Mean, variance, KS, drift score, PCA"],
  ["Drift compensation", "Align every batch to Batch 1"],
  ["Validation", "Multi-batch, multi-seed, significance tests"],
];

export async function renderOverview() {
  const [overview, compensation] = await Promise.all([
    apiClient.get("/api/overview"),
    apiClient.get("/api/compensation"),
  ]);

  byId("total-samples").textContent = overview.samples.toLocaleString();
  byId("total-sensors").textContent = overview.sensors;
  byId("total-batches").textContent = overview.batches;
  byId("total-gases").textContent = overview.gas_classes;
  byId("hero-model").textContent = overview.selected_model;
  byId("hero-method").textContent = overview.best_method_label;
  byId("selected-model").textContent = overview.selected_model;
  byId("kpi-before").textContent = `${overview.avg_before}%`;
  byId("kpi-after").textContent = `${overview.avg_after}%`;
  byId("kpi-gain").textContent = `${formatSigned(overview.improvement)} pp`;
  byId("kpi-err").textContent = `${formatNumber(overview.relative_error_reduction, 1)}%`;

  chartRegistry.render("gasChart", {
    type: "bar",
    data: {
      labels: overview.gas_distribution.map((item) => item.gas),
      datasets: [
        {
          label: "Samples",
          data: overview.gas_distribution.map((item) => item.count),
          backgroundColor: PALETTE,
          borderRadius: 8,
        },
      ],
    },
    options: { plugins: { legend: { display: false } } },
  });

  byId("workflow").innerHTML = WORKFLOW_STEPS.map(
    ([title, subtitle], idx) =>
      `<div><span>${String(idx + 1).padStart(2, "0")}</span><b>${title}</b><small>${subtitle}</small></div>`
  ).join("");

  renderBeforeAfterBars("dashBA", compensation.before_after);
}
