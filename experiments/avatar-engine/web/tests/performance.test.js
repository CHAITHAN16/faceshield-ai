import test from "node:test";
import assert from "node:assert/strict";

import { formatPerformance, RollingPerformance } from "../src/performance.js";

test("rolling performance keeps only its configured window and reports percentiles", () => {
  const metrics = new RollingPerformance(4);
  [1, 2, 3, 4, 100].forEach((value) => metrics.add("latency", value));
  assert.deepEqual(metrics.summary("latency"), {
    latest: 100,
    mean: 27.25,
    p50: 3,
    p95: 100,
    count: 4,
  });
  assert.equal(formatPerformance(metrics.summary("latency"), 0), "100 / 3 / 100");
});

test("invalid samples are ignored and empty windows are clear", () => {
  const metrics = new RollingPerformance();
  metrics.add("latency", Number.NaN);
  metrics.add("latency", -1);
  assert.equal(metrics.summary("latency"), null);
  assert.equal(formatPerformance(null), "—");
});
