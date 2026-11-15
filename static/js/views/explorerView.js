import { apiClient } from "../core/apiClient.js";
import { chartRegistry } from "../core/chartFactory.js";
import { PALETTE, buildBatchLabels, byId, renderTable } from "../core/dom.js";

function paintCorrelationMatrix(matrix) {
  const canvas = byId("correlationChart");
  const size = Math.min(canvas.parentElement.clientWidth || 380, 380);
  canvas.width = size;
  canvas.height = size;

  const ctx = canvas.getContext("2d");
  const cellSize = size / matrix.length;
  matrix.forEach((row, rIdx) => {
    row.forEach((corr, cIdx) => {
      const normalized = (corr + 1) / 2;
      const r = Math.round(255 * normalized);
      const g = Math.round(80 + 60 * (1 - Math.abs(corr)));
      const b = Math.round(255 * (1 - normalized));
      ctx.fillStyle = `rgb(${r},${g},${b})`;
      ctx.fillRect(cIdx * cellSize, rIdx * cellSize, Math.ceil(cellSize), Math.ceil(cellSize));
    });
  });
}

export async function renderExplorer() {
  const eda = await apiClient.get("/api/eda");

  renderTable(
    "sensor-table",
    eda.sensor_statistics.map((row) => [row.sensor, row.mean, row.std, row.min, row.max])
  );

  const gases = Object.keys(eda.batch_gas);
  chartRegistry.render("batchSizeChart", {
    type: "bar",
    data: {
      labels: buildBatchLabels(),
      datasets: gases.map((gas, idx) => ({
        label: gas,
        data: eda.batch_gas[gas],
        backgroundColor: PALETTE[idx],
      })),
    },
    options: {
      scales: {
        x: { stacked: true },
        y: { stacked: true, title: { display: true, text: "Samples" } },
      },
    },
  });

  const s1 = eda.histogram.sensor_1;
  chartRegistry.render("sensorHistogram", {
    type: "bar",
    data: {
      labels: s1.bins.slice(0, -1).map((edge) => edge.toFixed(0)),
      datasets: [
        {
          label: "Frequency",
          data: s1.counts,
          backgroundColor: "#6366f1",
          borderRadius: 4,
        },
      ],
    },
    options: { plugins: { legend: { display: false } } },
  });

  paintCorrelationMatrix(eda.correlation);
}
