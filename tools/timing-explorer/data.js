const TimingData = (() => {
  const fields = [
    { key: "SR", label: "图像重建", group: "registration" },
    { key: "FE", label: "特征提取", group: "registration" },
    { key: "PS", label: "参数筛选", group: "registration" },
    { key: "SR_auth", label: "图像重建", group: "authentication" },
    { key: "FE_auth", label: "特征提取", group: "authentication" },
  ];

  function parseTimingCsv(text, filename = "CSV 文件") {
    const lines = text.replace(/^\uFEFF/, "").split(/\r?\n/);
    const firstLine = lines.findIndex((line) => line.trim() !== "");
    if (firstLine === -1) {
      throw new Error(filename + " 为空");
    }

    const delimiter = lines[firstLine].includes(";") ? ";" : ",";
    const headers = lines[firstLine].split(delimiter).map((value) => value.trim().replace(/^"|"$/g, ""));
    for (const { key } of fields) {
      const occurrences = headers.filter((header) => header === key).length;
      if (occurrences !== 1) {
        throw new Error(filename + " 的表头需要恰好一个 " + key + " 列");
      }
    }

    const rows = [];
    for (let index = firstLine + 1; index < lines.length; index += 1) {
      if (lines[index].trim() === "") {
        continue;
      }

      const cells = lines[index].split(delimiter).map((value) => value.trim().replace(/^"|"$/g, ""));
      if (cells.length !== headers.length) {
        throw new Error(filename + " 第 " + (index + 1) + " 行的列数与表头不一致");
      }

      const row = {};
      for (const { key } of fields) {
        const raw = cells[headers.indexOf(key)];
        const seconds = Number(raw);
        if (raw === "" || !Number.isFinite(seconds) || seconds < 0) {
          throw new Error(filename + " 第 " + (index + 1) + " 行的 " + key + " 需要是非负秒数");
        }
        row[key] = seconds;
      }
      rows.push(row);
    }

    if (rows.length === 0) {
      throw new Error(filename + " 没有耗时记录");
    }
    return rows;
  }

  function statistic(values, method) {
    if (method === "mean") {
      return values.reduce((sum, value) => sum + value, 0) / values.length;
    }
    if (method === "median") {
      const sorted = [...values].sort((left, right) => left - right);
      const middle = Math.floor(sorted.length / 2);
      return sorted.length % 2 === 0
        ? (sorted[middle - 1] + sorted[middle]) / 2
        : sorted[middle];
    }
    throw new Error("未知统计方式 " + method);
  }

  function summarize(rows, method = "mean") {
    if (rows.length === 0) {
      throw new Error("没有可统计的记录");
    }
    const summary = { count: rows.length };
    for (const { key } of fields) {
      summary[key] = statistic(rows.map((row) => row[key]), method);
    }
    summary.registrationTotal = statistic(
      rows.map((row) => row.SR + row.FE + row.PS),
      method,
    );
    summary.authenticationTotal = statistic(
      rows.map((row) => row.SR_auth + row.FE_auth),
      method,
    );
    return summary;
  }

  function formatSeconds(seconds) {
    return seconds < 1
      ? (seconds * 1000).toFixed(2) + " ms"
      : seconds.toFixed(2) + " s";
  }

  function exportSummaryCsv(runs, method) {
    function cell(value) {
      let text = String(value);
      if (/^[=+\-@\t\r]/.test(text)) {
        text = "'" + text;
      }
      return '"' + text.replace(/"/g, '""') + '"';
    }

    const headers = ["file", "statistic", "count", ...fields.map((field) => field.key), "registration_total", "authentication_total"];
    const lines = [headers.map(cell).join(",")];
    for (const run of runs) {
      const summary = summarize(run.rows, method);
      const values = [run.name, method, summary.count, ...fields.map((field) => summary[field.key]), summary.registrationTotal, summary.authenticationTotal];
      lines.push(values.map(cell).join(","));
    }
    return "\uFEFF" + lines.join("\r\n") + "\r\n";
  }

  return { fields, parseTimingCsv, summarize, formatSeconds, exportSummaryCsv };
})();

if (typeof module !== "undefined" && module.exports) {
  module.exports = TimingData;
}
if (typeof window !== "undefined") {
  window.TimingData = TimingData;
}
