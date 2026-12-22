(() => {
  "use strict";

  const { fields, parseTimingCsv, summarize, formatSeconds, exportSummaryCsv } = window.TimingData;
  const runs = [];
  const pageSize = 20;
  let selectedId = null;
  let nextId = 1;
  let rowPage = 0;

  const elements = {
    fileInput: document.querySelector("#file-input"),
    dropZone: document.querySelector("#drop-zone"),
    sampleButton: document.querySelector("#sample-button"),
    exportButton: document.querySelector("#export-button"),
    clearButton: document.querySelector("#clear-button"),
    error: document.querySelector("#error-message"),
    results: document.querySelector("#results"),
    count: document.querySelector("#file-count"),
    runSelect: document.querySelector("#run-select"),
    cards: document.querySelector("#summary-cards"),
    registrationChart: document.querySelector("#registration-chart"),
    authenticationChart: document.querySelector("#authentication-chart"),
    comparisonBody: document.querySelector("#comparison-body"),
    rowBody: document.querySelector("#row-body"),
    pageInfo: document.querySelector("#page-info"),
    previousPage: document.querySelector("#previous-page"),
    nextPage: document.querySelector("#next-page"),
  };

  function addRun(name, rows) {
    const id = String(nextId++);
    runs.push({ id, name, rows });
    selectedId = id;
    rowPage = 0;
  }

  function showErrors(messages) {
    elements.error.hidden = messages.length === 0;
    elements.error.textContent = messages.join("；");
  }

  async function importFiles(fileList) {
    const errors = [];
    for (const file of fileList) {
      if (!file.name.toLowerCase().endsWith(".csv")) {
        errors.push(file.name + " 不是 CSV 文件");
        continue;
      }
      if (file.size > 5 * 1024 * 1024) {
        errors.push(file.name + " 超过 5 MB，请分批导出记录");
        continue;
      }
      try {
        addRun(file.name, parseTimingCsv(await file.text(), file.name));
      } catch (error) {
        errors.push(error.message);
      }
    }
    showErrors(errors);
    render();
  }

  function getMethod() {
    return document.querySelector('input[name="method"]:checked').value;
  }

  function makeSummaryCard(label, value) {
    const card = document.createElement("div");
    card.className = "card summary-card";
    const caption = document.createElement("p");
    caption.textContent = label;
    const number = document.createElement("strong");
    number.textContent = value;
    card.append(caption, number);
    return card;
  }

  function renderChart(container, summary, group) {
    container.replaceChildren();
    container.classList.toggle("auth", group === "authentication");
    const stages = fields.filter((field) => field.group === group);
    const largest = Math.max(...stages.map((stage) => summary[stage.key]));
    for (const stage of stages) {
      const row = document.createElement("div");
      const label = document.createElement("div");
      label.className = "bar-label";
      const name = document.createElement("span");
      name.textContent = stage.label;
      const time = document.createElement("strong");
      time.textContent = formatSeconds(summary[stage.key]);
      label.append(name, time);

      const track = document.createElement("div");
      track.className = "bar-track";
      const fill = document.createElement("div");
      fill.className = "bar-fill";
      fill.style.width = (largest === 0 ? 0 : summary[stage.key] / largest * 100) + "%";
      track.append(fill);
      row.append(label, track);
      container.append(row);
    }
  }

  function renderComparison(method) {
    elements.comparisonBody.replaceChildren();
    for (const run of runs) {
      const summary = summarize(run.rows, method);
      const row = document.createElement("tr");
      row.className = "table-row";
      row.classList.toggle("selected", run.id === selectedId);
      const nameCell = document.createElement("td");
      const selectButton = document.createElement("button");
      selectButton.type = "button";
      selectButton.className = "button text-button";
      selectButton.textContent = run.name;
      selectButton.setAttribute("aria-label", "查看 " + run.name + " 的阶段明细");
      selectButton.addEventListener("click", () => {
        selectedId = run.id;
        rowPage = 0;
        render();
      });
      nameCell.append(selectButton);
      row.append(nameCell);
      for (const value of [String(summary.count), formatSeconds(summary.registrationTotal), formatSeconds(summary.authenticationTotal)]) {
        const cell = document.createElement("td");
        cell.textContent = value;
        row.append(cell);
      }
      elements.comparisonBody.append(row);
    }
  }

  function renderRows(run) {
    elements.rowBody.replaceChildren();
    const start = rowPage * pageSize;
    for (const [index, record] of run.rows.slice(start, start + pageSize).entries()) {
      const row = document.createElement("tr");
      const values = [
        start + index + 1,
        record.SR, record.FE, record.PS,
        record.SR + record.FE + record.PS,
        record.SR_auth, record.FE_auth,
        record.SR_auth + record.FE_auth,
      ];
      for (const value of values) {
        const cell = document.createElement("td");
        cell.textContent = String(value);
        row.append(cell);
      }
      elements.rowBody.append(row);
    }
    const pages = Math.ceil(run.rows.length / pageSize);
    elements.pageInfo.textContent = "第 " + (rowPage + 1) + " / " + pages + " 页 · 共 " + run.rows.length + " 条";
    elements.previousPage.disabled = rowPage === 0;
    elements.nextPage.disabled = rowPage >= pages - 1;
  }

  function render() {
    elements.results.hidden = runs.length === 0;
    if (runs.length === 0) return;

    elements.count.textContent = runs.length + " 份文件 · 选择一份查看阶段明细";
    elements.runSelect.replaceChildren();
    for (const run of runs) {
      const option = document.createElement("option");
      option.value = run.id;
      option.textContent = run.name;
      elements.runSelect.append(option);
    }
    elements.runSelect.value = selectedId;

    const run = runs.find((item) => item.id === selectedId);
    const method = getMethod();
    const summary = summarize(run.rows, method);
    elements.cards.replaceChildren(
      makeSummaryCard("记录行数", String(summary.count)),
      makeSummaryCard("注册总耗时", formatSeconds(summary.registrationTotal)),
      makeSummaryCard("逐帧认证总耗时", formatSeconds(summary.authenticationTotal)),
    );
    renderChart(elements.registrationChart, summary, "registration");
    renderChart(elements.authenticationChart, summary, "authentication");
    renderComparison(method);
    renderRows(run);
  }

  elements.fileInput.addEventListener("change", async (event) => {
    await importFiles(event.target.files);
    event.target.value = "";
  });
  elements.dropZone.addEventListener("dragover", (event) => {
    event.preventDefault();
    elements.dropZone.classList.add("drag-over");
  });
  elements.dropZone.addEventListener("dragleave", () => elements.dropZone.classList.remove("drag-over"));
  elements.dropZone.addEventListener("drop", async (event) => {
    event.preventDefault();
    elements.dropZone.classList.remove("drag-over");
    await importFiles(event.dataTransfer.files);
  });
  elements.sampleButton.addEventListener("click", () => {
    const existing = runs.find((run) => run.name === "示例记录（模拟数据）");
    if (existing) {
      selectedId = existing.id;
      showErrors([]);
      render();
      return;
    }
    const sample = "SR;FE;PS;SR_auth;FE_auth\n1.31;0.74;0.22;0.046;0.012\n1.24;0.81;0.25;0.051;0.014\n1.48;0.76;0.23;0.048;0.011";
    addRun("示例记录（模拟数据）", parseTimingCsv(sample));
    showErrors([]);
    render();
  });
  elements.clearButton.addEventListener("click", () => {
    runs.length = 0;
    selectedId = null;
    rowPage = 0;
    showErrors([]);
    render();
  });
  elements.exportButton.addEventListener("click", () => {
    const method = getMethod();
    const csv = exportSummaryCsv(runs, method);
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = "timing-summary-" + method + ".csv";
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 0);
  });
  elements.runSelect.addEventListener("change", (event) => {
    selectedId = event.target.value;
    rowPage = 0;
    render();
  });
  elements.previousPage.addEventListener("click", () => {
    rowPage -= 1;
    render();
  });
  elements.nextPage.addEventListener("click", () => {
    rowPage += 1;
    render();
  });
  document.querySelectorAll('input[name="method"]').forEach((input) => {
    input.addEventListener("change", render);
  });
})();
