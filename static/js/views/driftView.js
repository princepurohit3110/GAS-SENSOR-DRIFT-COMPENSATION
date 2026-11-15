import { apiClient } from "../core/apiClient.js";
import { chartRegistry } from "../core/chartFactory.js";
import {
  PALETTE,
  buildBatchLabels,
  byId,
  formatNumber,
  formatPValue,
  renderTable,
} from "../core/dom.js";

let cachedDriftPayload = null;

function ensureDriftSelectorsPopulated() {
  const sensorSelect = byId("sensor-select");
  if (!sensorSelect.options.length) {
    sensorSelect.innerHTML = Array.from(
      { length: 128 },
      (_, idx) => `<option value="${idx}">Sensor ${idx + 1}</option>`
    ).join("");
    byId("dist-batch").innerHTML = Array.from(
      { length: 9 },
      (_, idx) =>
        `<option value="${idx + 2}"${idx === 8 ? " selected" : ""}>Batch ${idx + 2}</option>`
    ).join("");
  }
}

function renderPcaScatter(canvasId, points) {
  const batches = [...new Set(points.map((pt) => pt.batch))];
  chartRegistry.render(canvasId, {
    type: "scatter",
    data: {
      datasets: batches.map((batchId, idx) => ({
        label: `Batch ${batchId}`,
        data: points.filter((pt) => pt.batch === batchId).map((pt) => ({ x: pt.x, y: pt.y })),
        backgroundColor: `${PALETTE[idx]}AA`,
        pointRadius: 3,
      })),
    },
    options: {
      scales: {
        x: { title: { display: true, text: "PC1" } },
        y: { title: { display: true, text: "PC2" } },
      },
    },
  });
}

export function refreshSensorTrajectory() {
  if (!cachedDriftPayload) return;
  const sensorIdx = Number(byId("sensor-select").value);
  const means = cachedDriftPayload.sensor_mean.map((row) => row[sensorIdx]);
  const stds = cachedDriftPayload.sensor_std.map((row) => row[sensorIdx]);

  chartRegistry.render("sensorStatsChart", {
    type: "line",
    data: {
      labels: buildBatchLabels(),
      datasets: [
        {
          label: "Mean",
          data: means,
          borderColor: "#4f46e5",
          backgroundColor: "#4f46e5",
          tension: 0.3,
          pointRadius: 4,
        },
        {
          label: "Mean + Std",
          data: means.map((m, idx) => m + stds[idx]),
          borderColor: "#a5b4fc",
          borderDash: [5, 4],
          pointRadius: 0,
        },
        {
          label: "Mean - Std",
          data: means.map((m, idx) => m - stds[idx]),
          borderColor: "#a5b4fc",
          borderDash: [5, 4],
          pointRadius: 0,
        },
      ],
    },
  });
}

export async function refreshDistributionOverlay() {
  const sensor = byId("dist-sensor").value;
  const batchId = byId("dist-batch").value;
  const dist = await apiClient.get(`/api/drift/distribution?sensor=${sensor}&batch=${batchId}`);

  [
    ["distRaw", dist.raw],
    ["distComp", dist.comp],
  ].forEach(([canvasId, hist]) => {
    const midpoints = hist.edges
      .slice(0, -1)
      .map((edge, idx) => ((edge + hist.edges[idx + 1]) / 2).toPrecision(3));
    chartRegistry.render(canvasId, {
      type: "line",
      data: {
        labels: midpoints,
        datasets: [
          {
            label: "Batch 1",
            data: hist.ref,
            borderColor: "#4f46e5",
            backgroundColor: "rgba(79,70,229,.25)",
            fill: true,
            tension: 0.35,
            pointRadius: 0,
          },
          {
            label: `Batch ${batchId}`,
            data: hist.cur,
            borderColor: "#f59e0b",
            backgroundColor: "rgba(245,158,11,.25)",
            fill: true,
            tension: 0.35,
            pointRadius: 0,
          },
        ],
      },
      options: { scales: { y: { title: { display: true, text: "% of samples" } } } },
    });
  });
}

export async function renderDrift() {
  const drift = (cachedDriftPayload = await apiClient.get("/api/drift"));
  const compKey = `drift_score_${drift.best_method}`;

  chartRegistry.render("driftScoreChart", {
    type: "line",
    data: {
      labels: drift.rows.map((row) => `Batch ${row.batch}`),
      datasets: [
        {
          label: "Drift score (raw)",
          data: drift.rows.map((row) => row.drift_score),
          borderColor: "#dc2626",
          backgroundColor: "rgba(220,38,38,.12)",
          fill: true,
          tension: 0.3,
        },
        {
          label: "Drift score (compensated)",
          data: drift.rows.map((row) => row[compKey]),
          borderColor: "#059669",
          backgroundColor: "rgba(5,150,105,.12)",
          fill: true,
          tension: 0.3,
        },
      ],
    },
    options: { scales: { y: { min: 0, title: { display: true, text: "Mean KS statistic" } } } },
  });

  chartRegistry.render("driftMetricsChart", {
    type: "bar",
    data: {
      labels: drift.rows.map((row) => `Batch ${row.batch}`),
      datasets: [
        {
          label: "Mean shift (σ)",
          data: drift.rows.map((row) => row.mean_shift),
          backgroundColor: "#6366f1",
          borderRadius: 4,
        },
        {
          label: "Variance shift",
          data: drift.rows.map((row) => row.var_shift),
          backgroundColor: "#f59e0b",
          borderRadius: 4,
        },
      ],
    },
  });

  ensureDriftSelectorsPopulated();
  refreshSensorTrajectory();
  await refreshDistributionOverlay();

  chartRegistry.render("driftAccChart", {
    type: "scatter",
    data: {
      datasets: [
        {
          label: "Batches 2-10",
          data: drift.vs_accuracy.map((pt) => ({ x: pt.drift, y: pt.acc, b: pt.batch })),
          backgroundColor: "#4f46e5",
          pointRadius: 7,
        },
      ],
    },
    options: {
      scales: {
        x: { title: { display: true, text: "Drift score" } },
        y: { title: { display: true, text: "Accuracy (%)" } },
      },
      plugins: {
        tooltip: {
          callbacks: {
            label: (ctx) => `Batch ${ctx.raw.b}: drift ${ctx.raw.x}, accuracy ${ctx.raw.y}%`,
          },
        },
      },
    },
  });

  const corr = drift.correlation;
  byId("drift-corr").innerHTML =
    `Pearson r = <b>${formatNumber(corr.pearson_r, 3)}</b> (p ${formatPValue(corr.pearson_p)}), ` +
    `Spearman ρ = <b>${formatNumber(corr.spearman_rho, 3)}</b> (p ${formatPValue(corr.spearman_p)}). ` +
    "A strongly negative value means batches with a higher drift score are classified less accurately.";

  renderTable(
    "drift-table",
    drift.rows.map((row) => [
      `Batch ${row.batch}`,
      formatNumber(row.mean_shift, 3),
      formatNumber(row.var_shift, 3),
      formatNumber(row.ks_pooled, 3),
      formatNumber(row.drift_score, 3),
      formatNumber(row[compKey], 3),
    ])
  );

  const explainedSum = (drift.pca.before.explained[0] + drift.pca.before.explained[1]) * 100;
  byId("pca-var").textContent = `PC1+PC2 explain ${formatNumber(explainedSum, 1)}% variance (raw)`;
  renderPcaScatter("pcaBefore", drift.pca.before.points);
  renderPcaScatter("pcaAfter", drift.pca.after.points);
}
