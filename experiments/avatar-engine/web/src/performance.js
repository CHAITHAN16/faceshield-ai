export class RollingPerformance {
  constructor(capacity = 300) {
    if (!Number.isInteger(capacity) || capacity <= 0) throw new Error("capacity must be a positive integer");
    this.capacity = capacity;
    this.values = new Map();
  }

  add(name, value) {
    const number = Number(value);
    if (!Number.isFinite(number) || number < 0) return;
    const samples = this.values.get(name) ?? [];
    samples.push(number);
    if (samples.length > this.capacity) samples.shift();
    this.values.set(name, samples);
  }

  summary(name) {
    const samples = this.values.get(name) ?? [];
    if (!samples.length) return null;
    const ordered = [...samples].sort((a, b) => a - b);
    const percentile = (value) => ordered[Math.ceil((value / 100) * ordered.length) - 1];
    return {
      latest: samples[samples.length - 1],
      mean: samples.reduce((sum, item) => sum + item, 0) / samples.length,
      p50: percentile(50),
      p95: percentile(95),
      count: samples.length,
    };
  }
}

export function formatPerformance(summary, digits = 1) {
  if (!summary) return "—";
  return `${summary.latest.toFixed(digits)} / ${summary.p50.toFixed(digits)} / ${summary.p95.toFixed(digits)}`;
}
