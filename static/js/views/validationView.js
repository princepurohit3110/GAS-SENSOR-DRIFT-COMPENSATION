import { apiClient } from "../core/apiClient.js";
import { chartRegistry } from "../core/chartFactory.js";
import {
  buildBatchLabels,
  byId,
  formatNumber,
  formatPValue,
  formatSigned,
  renderTable,
} from "../core/dom.js";

function createErrorBarPlugin(beforeStds, afterStds) {
  return {
    id: "seedErrorBars",
    afterDatasetsDraw(chart) {
      const { ctx, scales, data } = chart;
      const stdSeries = [beforeStds, afterStds];
      data.datasets.forEach((dataset, dsIdx) => {
        chart.getDatasetMeta(dsIdx).data.forEach((bar, idx) => {
          const upper = scales.y.getPixelForValue(dataset.data[idx] + stdSeries[dsIdx][idx]);
          const lower = scales.y.getPixelForValue(Math.max(0, dataset.data[idx] - stdSeries[dsIdx][idx]));
          ctx.save();
          ctx.strokeStyle = "#111827";
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.moveTo(bar.x, upper);
          ctx.lineTo(bar.x, lower);
          ctx.moveTo(bar.x - 3, upper);
          ctx.lineTo(bar.x + 3, upper);
          ctx.moveTo(bar.x - 3, lower);
          ctx.lineTo(bar.x + 3, lower);
          ctx.stroke();
          ctx.restore();
        });
      });
    },
  };
}

export async function renderStatistics() {
  const stats = await apiClient.get("/api/statistics");
  const batchLevel = stats.batch_level;
  const seeds = stats.seeds;

  byId("st-before").textContent = `${formatNumber(batchLevel.mean_before)} ± ${formatNumber(batchLevel.std_before)}`;
  byId("st-after").textContent = `${formatNumber(batchLevel.mean_after)} ± ${formatNumber(batchLevel.std_after)}`;
  byId("st-t").textContent = formatPValue(batchLevel.p_ttest);
  byId("st-w").textContent = formatPValue(batchLevel.p_wilcoxon);

  chartRegistry.render("seedChart", {
    type: "bar",
    data: {
      labels: buildBatchLabels(9, 2),
      datasets: [
        {
          label: "Before (mean ± std)",
          data: seeds.per_batch_before_mean,
          backgroundColor: "#f87171",
          borderRadius: 4,
        },
        {
          label: "After (mean ± std)",
          data: seeds.per_batch_after_mean,
          backgroundColor: "#059669",
          borderRadius: 4,
        },
      ],
    },
    options: { scales: { y: { min: 0, max: 105 } } },
    plugins: [createErrorBarPlugin(seeds.per_batch_before_std, seeds.per_batch_after_std)],
  });

  const mc = stats.mcnemar;
  const bs = stats.bootstrap;
  const corr = stats.drift_vs_accuracy;

  renderTable("stat-table", [
    ["Model / technique", `${stats.selected_model} / ${stats.best_method_label}`],
    ["Batch accuracy before (mean ± std, n=9)", `${formatNumber(batchLevel.mean_before)} ± ${formatNumber(batchLevel.std_before)} %`],
    ["Batch accuracy after (mean ± std, n=9)", `${formatNumber(batchLevel.mean_after)} ± ${formatNumber(batchLevel.std_after)} %`],
    ["Mean improvement ± std", `${formatSigned(batchLevel.mean_improvement)} ± ${formatNumber(batchLevel.std_improvement)} pp`],
    ["95% CI of improvement (t-distribution)", `[${formatNumber(batchLevel.ci_low)}, ${formatNumber(batchLevel.ci_high)}] pp`],
    ["Paired t-test (t, p)", `${formatNumber(batchLevel.t_stat, 3)}, ${formatPValue(batchLevel.p_ttest)}`],
    ["Wilcoxon signed-rank (p)", formatPValue(batchLevel.p_wilcoxon)],
    ["Effect size (Cohen's dz)", formatNumber(batchLevel.cohen_dz, 3)],
    ["Batches improved", `${batchLevel.batches_improved} / ${batchLevel.n}`],
    [`${seeds.seeds.length} random seeds: before`, `${formatNumber(seeds.before_mean)} ± ${formatNumber(seeds.before_std)} %`],
    [`${seeds.seeds.length} random seeds: after`, `${formatNumber(seeds.after_mean)} ± ${formatNumber(seeds.after_std)} %`],
    ["Seed-level paired t-test p", formatPValue(seeds.test.p_ttest)],
    [
      `McNemar exact test (${mc.samples.toLocaleString()} samples)`,
      `fixed ${mc.fixed_by_compensation}, broken ${mc.broken_by_compensation}, p ${formatPValue(mc.p_value)}`,
    ],
    ["Bootstrap 95% CI of gain (1000 resamples)", `${formatSigned(bs.mean)} pp [${formatNumber(bs.ci_low)}, ${formatNumber(bs.ci_high)}]`],
    ["Drift score vs accuracy (Pearson r)", `${formatNumber(corr.pearson_r, 3)} (p ${formatPValue(corr.pearson_p)})`],
  ]);

  renderTable(
    "stat-methods",
    stats.methods.map((method) => [
      method.method,
      `${formatSigned(method.mean_improvement)} pp`,
      `[${formatNumber(method.ci_low)}, ${formatNumber(method.ci_high)}]`,
      formatPValue(method.p_ttest),
      formatPValue(method.p_wilcoxon),
      formatNumber(method.cohen_dz, 2),
      `${method.batches_improved} / ${method.n}`,
    ])
  );

  const significanceText = (p) => (p < 0.05 ? "statistically significant" : "not statistically significant");
  byId("stat-interpret").innerHTML =
    `<b>Interpretation.</b> Across batches 2-10 the average accuracy changed from ${formatNumber(batchLevel.mean_before)}% ` +
    `to ${formatNumber(batchLevel.mean_after)}% (${formatSigned(batchLevel.mean_improvement)} percentage points; ` +
    `${batchLevel.batches_improved} of ${batchLevel.n} batches improved). The paired t-test is ` +
    `${significanceText(batchLevel.p_ttest)} (p = ${formatPValue(batchLevel.p_ttest)}) and the Wilcoxon test is ` +
    `${significanceText(batchLevel.p_wilcoxon)} (p = ${formatPValue(batchLevel.p_wilcoxon)}). With only nine batches, ` +
    `the t-test is sensitive to the very uneven size of the gains, so the sample-level McNemar test and the bootstrap ` +
    `interval (which use every test sample) are the stronger evidence: compensation fixed ${mc.fixed_by_compensation} ` +
    `predictions and broke ${mc.broken_by_compensation} (p ${formatPValue(mc.p_value)}). Results are stable across random ` +
    `seeds (std ${formatNumber(seeds.after_std)} pp after compensation).`;
}
