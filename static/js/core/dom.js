export const PALETTE = [
  "#4f46e5",
  "#059669",
  "#f59e0b",
  "#dc2626",
  "#0ea5e9",
  "#8b5cf6",
  "#ec4899",
  "#14b8a6",
  "#84cc16",
  "#64748b",
];

export function byId(id) {
  return document.getElementById(id);
}

export function formatNumber(value, decimals = 2) {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "-";
  }
  return Number(value).toFixed(decimals);
}

export function formatSigned(value, decimals = 2) {
  const prefix = value > 0 ? "+" : "";
  return `${prefix}${formatNumber(value, decimals)}`;
}

export function formatPValue(value) {
  if (value === null || value === undefined) {
    return "-";
  }
  return value < 0.001 ? "< 0.001" : Number(value).toFixed(4);
}

export function buildBatchLabels(count = 10, startFrom = 1) {
  return Array.from({ length: count }, (_, idx) => `B${idx + startFrom}`);
}

export function signedGainClass(cellValue) {
  if (
    typeof cellValue === "string" &&
    (cellValue.startsWith("+") || cellValue.startsWith("-")) &&
    !Number.isNaN(Number.parseFloat(cellValue))
  ) {
    return cellValue.startsWith("+") ? ' class="pos"' : ' class="neg"';
  }
  return "";
}

export function renderTable(tbodyId, rows, cellClassFn = null) {
  const html = rows
    .map((cells) => {
      const cols = cells
        .map((val, colIdx) => {
          const attr = cellClassFn ? cellClassFn(val, colIdx) : "";
          return `<td${attr}>${val}</td>`;
        })
        .join("");
      return `<tr>${cols}</tr>`;
    })
    .join("");
  byId(tbodyId).innerHTML = html;
}

export function renderConfusionHeatmap(containerId, labels, matrix) {
  const headerCells = labels.map((label) => `<th>${label}</th>`).join("");
  const bodyRows = matrix
    .map((row, rIdx) => {
      const rowTotal = row.reduce((sum, val) => sum + val, 0) || 1;
      const valueCells = row
        .map((val, cIdx) => {
          const ratio = val / rowTotal;
          const bg =
            rIdx === cIdx
              ? `rgba(5, 150, 105, ${0.12 + 0.75 * ratio})`
              : `rgba(220, 38, 38, ${Math.min(0.85, ratio * 2.2)})`;
          const ink = ratio > 0.55 ? "#ffffff" : "#111827";
          return `<td style="background:${bg};color:${ink}">${val}</td>`;
        })
        .join("");
      return `<tr><th>${labels[rIdx]}</th>${valueCells}</tr>`;
    })
    .join("");

  byId(containerId).innerHTML =
    `<table class="confusion-table"><tr><th>Actual \\ Pred</th>${headerCells}</tr>${bodyRows}</table>`;
}
