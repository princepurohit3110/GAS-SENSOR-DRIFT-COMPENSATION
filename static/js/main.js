import { byId } from "./core/dom.js";
import { renderCompensation } from "./views/compensationView.js";
import {
  refreshDistributionOverlay,
  refreshSensorTrajectory,
  renderDrift,
} from "./views/driftView.js";
import { renderExplorer } from "./views/explorerView.js";
import {
  refreshConfusionMatrix,
  renderClassification,
  renderCrossBatch,
  renderSelection,
} from "./views/modelsView.js";
import { renderOverview } from "./views/overviewView.js";
import { exportResultsCsv, renderPipeline } from "./views/pipelineView.js";
import {
  clearPredictorForm,
  initializePredictorForm,
  loadRandomSample,
  runPrediction,
} from "./views/predictorView.js";
import { renderStatistics } from "./views/validationView.js";

const SECTION_REGISTRY = {
  dashboard: { title: "Gas Classification under Sensor Drift", loader: null },
  eda: { title: "Dataset & EDA", loader: renderExplorer },
  classification: { title: "Model Performance", loader: renderClassification },
  selection: { title: "Model Selection", loader: renderSelection },
  crossbatch: { title: "Baseline Cross-Batch Analysis", loader: renderCrossBatch },
  drift: { title: "Sensor Drift Analysis", loader: renderDrift },
  compensation: { title: "Drift Compensation", loader: renderCompensation },
  statistics: { title: "Statistical Validation", loader: renderStatistics },
  pipeline: { title: "Final Model Pipeline", loader: renderPipeline },
  predict: { title: "Gas Prediction", loader: null },
  about: { title: "About Project", loader: null },
};

function navigateToSection(sectionId, triggerButton) {
  const entry = SECTION_REGISTRY[sectionId];
  if (!entry) return;

  document.querySelectorAll(".view-section").forEach((section) => {
    section.classList.toggle("is-active", section.id === sectionId);
  });
  document.querySelectorAll("#sidebar-nav .nav-link").forEach((btn) => {
    btn.classList.toggle("active", btn === triggerButton);
  });

  byId("page-title").textContent = entry.title;
  window.scrollTo(0, 0);

  if (entry.loader) {
    entry.loader().catch((err) => console.error(err));
  }
}

function bindEvents() {
  byId("sidebar-nav").addEventListener("click", (event) => {
    const button = event.target.closest(".nav-link[data-section]");
    if (button) {
      navigateToSection(button.dataset.section, button);
    }
  });

  byId("confusion-select").addEventListener("change", () => {
    refreshConfusionMatrix().catch((err) => console.error(err));
  });
  byId("sensor-select").addEventListener("change", refreshSensorTrajectory);
  byId("dist-sensor").addEventListener("change", () => {
    refreshDistributionOverlay().catch((err) => console.error(err));
  });
  byId("dist-batch").addEventListener("change", () => {
    refreshDistributionOverlay().catch((err) => console.error(err));
  });

  byId("download-csv-btn").addEventListener("click", exportResultsCsv);
  byId("load-sample-btn").addEventListener("click", () => {
    loadRandomSample().catch((err) => console.error(err));
  });
  byId("clear-inputs-btn").addEventListener("click", clearPredictorForm);
  byId("predict-btn").addEventListener("click", () => {
    runPrediction().catch((err) => console.error(err));
  });
}

window.addEventListener("DOMContentLoaded", () => {
  initializePredictorForm();
  bindEvents();
  renderOverview().catch((err) => console.error(err));
});
