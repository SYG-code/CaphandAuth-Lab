const assert = require("node:assert/strict");
const test = require("node:test");
const { parseTimingCsv, summarize, formatSeconds, exportSummaryCsv } = require("./data.js");

const header = "SR;FE;PS;SR_auth;FE_auth";

test("parses the pipeline's semicolon-delimited output", () => {
  const rows = parseTimingCsv(header + "\n1;2;3;0.01;0.02\n4;5;6;0.03;0.04\n");

  assert.equal(rows.length, 2);
  assert.deepEqual(rows[0], {
    SR: 1,
    FE: 2,
    PS: 3,
    SR_auth: 0.01,
    FE_auth: 0.02,
  });
  assert.equal(summarize(rows).registrationTotal, 10.5);
  assert.equal(summarize(rows).authenticationTotal, 0.05);
  assert.equal(summarize(rows, "median").PS, 4.5);
});

test("accepts comma-delimited files with reordered columns and a BOM", () => {
  const rows = parseTimingCsv("\uFEFFFE_auth,PS,SR,SR_auth,FE\n0.2,3,1,0.1,2", "sample.csv");
  assert.equal(rows[0].SR, 1);
  assert.equal(rows[0].FE_auth, 0.2);
});

test("uses the median of totals instead of the sum of stage medians", () => {
  const rows = parseTimingCsv(header + "\n10;0;0;0;0\n0;10;0;0;0\n0;0;10;0;0");
  assert.equal(summarize(rows, "median").registrationTotal, 10);
  assert.equal(summarize(rows, "median").SR, 0);
});

test("reports malformed input with file and line context", () => {
  assert.throws(() => parseTimingCsv("", "empty.csv"), /empty.csv.*为空/);
  assert.throws(() => parseTimingCsv("SR;FE\n1;2", "short.csv"), /short.csv.*PS/);
  assert.throws(() => parseTimingCsv(header + "\n", "header.csv"), /header.csv.*没有耗时记录/);
  assert.throws(() => parseTimingCsv(header + "\n1;2;3;4", "cols.csv"), /cols.csv 第 2 行.*列数/);
  assert.throws(() => parseTimingCsv(header + "\n1;2;-3;4;5", "negative.csv"), /negative.csv 第 2 行的 PS/);
  assert.throws(() => parseTimingCsv(header + "\n1;2;NaN;4;5", "nan.csv"), /nan.csv 第 2 行的 PS/);
  assert.throws(() => parseTimingCsv(header + "\n1;2;;4;5", "blank.csv"), /blank.csv 第 2 行的 PS/);
});

test("formats registration and per-frame timings in readable units", () => {
  assert.equal(formatSeconds(0.0123), "12.30 ms");
  assert.equal(formatSeconds(2.5), "2.50 s");
});

test("exports comparable numeric summaries and neutralizes spreadsheet formulas", () => {
  const rows = parseTimingCsv(header + "\n1;2;3;0.01;0.02");
  const csv = exportSummaryCsv([{ name: '=HYPERLINK("bad")', rows }], "mean");
  assert.ok(csv.startsWith("\uFEFF"));
  assert.match(csv, /"'=HYPERLINK\(""bad""\)"/);
  assert.match(csv, /"6","0.03"/);
});
