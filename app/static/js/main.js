(function () {
  const maxSize = 10 * 1024 * 1024;
  const allowedTypes = ["image/jpeg", "image/png"];

  function setupUpload() {
    const form = document.querySelector("[data-upload-form]");
    if (!form) return;

    const dropzone = form.querySelector("[data-dropzone]");
    const input = form.querySelector("[data-file-input]");
    const previewShell = form.querySelector("[data-preview-shell]");
    const preview = form.querySelector("[data-image-preview]");
    const clearButton = form.querySelector("[data-clear-file]");
    const error = form.querySelector("[data-upload-error]");
    const submit = form.querySelector("[data-submit-btn]");

    function showError(message) {
      error.textContent = message || "";
    }

    function validate(file) {
      if (!file) return "Please choose an MRI image to upload.";
      if (!allowedTypes.includes(file.type)) return "Unsupported file type. Please upload JPG, JPEG, or PNG.";
      if (file.size > maxSize) return "File is too large. Maximum allowed size is 10 MB.";
      return "";
    }

    function showPreview(file) {
      const message = validate(file);
      if (message) {
        showError(message);
        input.value = "";
        previewShell.classList.add("d-none");
        return;
      }
      showError("");
      const reader = new FileReader();
      reader.onload = function (event) {
        preview.src = event.target.result;
        previewShell.classList.remove("d-none");
      };
      reader.readAsDataURL(file);
    }

    input.addEventListener("change", function () {
      showPreview(input.files[0]);
    });

    ["dragenter", "dragover"].forEach(function (eventName) {
      dropzone.addEventListener(eventName, function (event) {
        event.preventDefault();
        dropzone.classList.add("drag-over");
      });
    });

    ["dragleave", "drop"].forEach(function (eventName) {
      dropzone.addEventListener(eventName, function (event) {
        event.preventDefault();
        dropzone.classList.remove("drag-over");
      });
    });

    dropzone.addEventListener("drop", function (event) {
      const file = event.dataTransfer.files[0];
      if (!file) return;
      const transfer = new DataTransfer();
      transfer.items.add(file);
      input.files = transfer.files;
      showPreview(file);
    });

    clearButton.addEventListener("click", function () {
      input.value = "";
      preview.src = "";
      previewShell.classList.add("d-none");
      showError("");
    });

    form.addEventListener("submit", function (event) {
      const message = validate(input.files[0]);
      if (message) {
        event.preventDefault();
        showError(message);
        return;
      }
      submit.disabled = true;
      submit.innerHTML = '<span class="spinner-border spinner-border-sm" aria-hidden="true"></span> Analyzing';
    });
  }

  function setupDeleteConfirmations() {
    document.querySelectorAll("[data-confirm-delete]").forEach(function (form) {
      form.addEventListener("submit", function (event) {
        if (!window.confirm("Delete this case record and its stored files?")) {
          event.preventDefault();
        }
      });
    });
  }

  function getChartData() {
    const node = document.getElementById("dashboard-data");
    if (!node || !window.Chart) return null;
    try {
      return JSON.parse(node.textContent);
    } catch (error) {
      return null;
    }
  }

  function setupCharts() {
    const data = getChartData();
    if (!data) return;

    Chart.defaults.font.family = 'Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    Chart.defaults.color = "#4B6278";
    Chart.defaults.plugins.tooltip.backgroundColor = "#071A2D";
    Chart.defaults.plugins.tooltip.titleColor = "#FFFFFF";
    Chart.defaults.plugins.tooltip.bodyColor = "#D7EEF6";
    Chart.defaults.plugins.tooltip.padding = 12;
    Chart.defaults.plugins.tooltip.cornerRadius = 8;

    const colors = {
      blue: "#0EA5E9",
      teal: "#14B8A6",
      red: "#EF4444",
      amber: "#F59E0B",
      navy: "#071A2D",
      grid: "#D8E5EE"
    };

    function doughnutChart(canvasId, chartData, palette) {
      const canvas = document.getElementById(canvasId);
      if (!canvas || !chartData) return;
      new Chart(canvas, {
        type: "doughnut",
        data: {
          labels: chartData.labels,
          datasets: [{
            data: chartData.values,
            backgroundColor: palette,
            borderWidth: 4,
            borderColor: "#FFFFFF",
            hoverOffset: 5
          }]
        },
        options: {
          responsive: true,
          plugins: {
            legend: {
              position: "bottom",
              labels: { usePointStyle: true, pointStyle: "circle", padding: 18, boxWidth: 8 }
            }
          },
          cutout: "66%"
        }
      });
    }

    doughnutChart("tumorPieChart", data.tumorPie, [colors.red, colors.teal]);
    doughnutChart("riskLevelChart", data.riskPie, [colors.teal, colors.amber, colors.red]);
    doughnutChart("reviewStatusChart", data.reviewPie, [colors.blue, colors.teal, colors.amber, colors.navy]);

    const line = document.getElementById("casesLineChart");
    if (line) {
      new Chart(line, {
        type: "line",
        data: {
          labels: data.casesLine.labels,
          datasets: [{
            label: "Cases",
            data: data.casesLine.values,
            borderColor: colors.blue,
            backgroundColor: "rgba(14, 165, 233, 0.14)",
            tension: 0.32,
            fill: true,
            pointRadius: 4,
            pointHoverRadius: 6,
            borderWidth: 3
          }]
        },
        options: {
          responsive: true,
          scales: {
            y: { beginAtZero: true, ticks: { precision: 0 }, grid: { color: "rgba(216, 229, 238, 0.75)" } },
            x: { grid: { display: false }, ticks: { maxRotation: 0 } }
          },
          plugins: { legend: { display: false } }
        }
      });
    }

    const bar = document.getElementById("confidenceBarChart");
    if (bar && data.confidenceBar) {
      new Chart(bar, {
        type: "bar",
        data: {
          labels: data.confidenceBar.labels,
          datasets: [{
            label: "Cases",
            data: data.confidenceBar.values,
            backgroundColor: [colors.amber, colors.blue, colors.teal, "#22C55E", colors.navy],
            borderRadius: 8,
            borderSkipped: false
          }]
        },
        options: {
          responsive: true,
          scales: {
            y: { beginAtZero: true, ticks: { precision: 0 }, grid: { color: "rgba(216, 229, 238, 0.75)" } },
            x: { grid: { display: false } }
          },
          plugins: { legend: { display: false } }
        }
      });
    }
  }

  document.addEventListener("DOMContentLoaded", function () {
    setupUpload();
    setupDeleteConfirmations();
    setupCharts();
  });
})();
