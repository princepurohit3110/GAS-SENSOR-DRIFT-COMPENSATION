import { byId } from "./dom.js";

/**
 * Manages Chart.js instances so canvases are cleanly torn down before re-rendering.
 */
class ChartRegistry {
  constructor() {
    this._instances = new Map();
  }

  render(canvasId, config) {
    const existing = this._instances.get(canvasId);
    if (existing) {
      existing.destroy();
    }

    const mergedConfig = {
      ...config,
      options: {
        responsive: true,
        maintainAspectRatio: false,
        ...(config.options || {}),
      },
    };

    const instance = new Chart(byId(canvasId), mergedConfig);
    this._instances.set(canvasId, instance);
    return instance;
  }
}

export const chartRegistry = new ChartRegistry();

export function renderBeforeAfterBars(canvasId, rows) {
  chartRegistry.render(canvasId, {
    type: "bar",
    data: {
      labels: rows.map((row) => `Batch ${row.batch}`),
      datasets: [
        {
          label: "Before compensation",
          data: rows.map((row) => row.acc_before),
          backgroundColor: "#f87171",
          borderRadius: 5,
        },
        {
          label: "After compensation",
          data: rows.map((row) => row.acc_after),
          backgroundColor: "#059669",
          borderRadius: 5,
        },
      ],
    },
    options: {
      scales: {
        y: {
          min: 0,
          max: 100,
          title: { display: true, text: "Accuracy (%)" },
        },
      },
    },
  });
}
