import { apiClient } from "../core/apiClient.js";
import { byId, formatNumber, formatSigned, renderTable, signedGainClass } from "../core/dom.js";

let exportedRows = [];

export async function renderPipeline() {
  const data = await apiClient.get("/api/pipeline");
  const stages = [
    ["Input", "128 sensor readings + the batch they belong to"],
    ["Preprocessing", "Type and range validation, finite-value check"],
    ["Drift compensation", `${data.method_label} (batch statistics from unlabelled samples)`],
    ["Selected model", `${data.selected_model} (after StandardScaler)`],
    ["Gas class", "Ethanol, Ethylene, Ammonia, Acetaldehyde, Acetone or Toluene"],
  ];

  byId("flow").innerHTML = stages
    .map(
      ([title, detail], idx) =>
        `<div class="flow-step"><div class="step-index">${idx + 1}</div><b>${title}</b><small>${detail}</small></div>` +
        (idx < stages.length - 1 ? '<div class="flow-arrow">→</div>' : "")
    )
    .join("");

  exportedRows = data.final_table;
  renderTable(
    "final-table",
    data.final_table.map((row) => [
      `Batch ${row.batch}`,
      formatNumber(row.drift_before, 3),
      formatNumber(row.drift_after, 3),
      `${row.acc_before}%`,
      `${row.acc_after}%`,
      `${formatSigned(row.improvement)} pp`,
      `${row.f1_before}%`,
      `${row.f1_after}%`,
    ]),
    signedGainClass
  );
}

export function exportResultsCsv() {
  const headers = [
    "batch",
    "drift_before",
    "drift_after",
    "acc_before",
    "acc_after",
    "improvement_pp",
    "f1_before",
    "f1_after",
  ];
  const csvLines = [
    headers.join(","),
    ...exportedRows.map((row) =>
      [
        row.batch,
        row.drift_before,
        row.drift_after,
        row.acc_before,
        row.acc_after,
        row.improvement,
        row.f1_before,
        row.f1_after,
      ].join(",")
    ),
  ];

  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([csvLines.join("\n")], { type: "text/csv" }));
  link.download = "final_results.csv";
  link.click();
}
