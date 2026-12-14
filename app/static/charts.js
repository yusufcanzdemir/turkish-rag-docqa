// Small SVG chart helpers for the statistics view (no external library, works offline).
// Charts are drawn at the container's real pixel width and never scaled, so text stays sharp;
// stats.js redraws them when their box changes width (ResizeObserver).
// Colours: categorical slots validated for this dark surface (#0a0a0a) with the dataviz
// validator (adjacent CVD dE >= 8.4, contrast >= 3:1); status colours come from the theme and
// always carry a text label. Every mark has a hover tooltip.

const Charts = (() => {
  const NS = "http://www.w3.org/2000/svg";
  // Fixed order, never cycled.
  const SERIES = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#9085e9"];
  const STATUS = { correct: "#3fb950", partial: "#d29922", incorrect: "#f85149", abstained: "#6e7681" };
  const INK = { text: "#e6edf3", muted: "#8b949e", grid: "#21262d", axis: "#30363d", surface: "#0a0a0a" };
  const FONT = 12.5;

  const tooltip = document.getElementById("tooltip");

  function el(name, attrs = {}, parent = null) {
    const node = document.createElementNS(NS, name);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (parent) parent.appendChild(node);
    return node;
  }

  function text(parent, x, y, content, attrs = {}) {
    const node = el("text", { x, y, fill: INK.muted, "font-size": FONT, ...attrs }, parent);
    node.textContent = content;
    return node;
  }

  const fmt = (v, digits = 2) => (v === null || v === undefined || Number.isNaN(Number(v)) ? "–" : Number(v).toFixed(digits));

  // Tooltip lines: [[title], [label, value], ...].
  function hover(node, lines) {
    node.addEventListener("mousemove", (event) => {
      tooltip.replaceChildren();
      lines.forEach(([label, value], i) => {
        const row = document.createElement("div");
        row.className = i === 0 ? "tooltip-title" : "tooltip-row";
        if (i === 0) row.textContent = label;
        else {
          const name = document.createElement("span");
          name.textContent = label;
          const val = document.createElement("strong");
          val.textContent = value;
          row.append(name, val);
        }
        tooltip.appendChild(row);
      });
      tooltip.hidden = false;
      const box = tooltip.getBoundingClientRect();
      tooltip.style.left = `${Math.min(event.clientX + 14, window.innerWidth - box.width - 8)}px`;
      tooltip.style.top = `${Math.min(event.clientY + 14, window.innerHeight - box.height - 8)}px`;
    });
    node.addEventListener("mouseleave", () => { tooltip.hidden = true; });
  }

  // The box width; ``min`` only while the box is not laid out yet (hidden view).
  function widthOf(container, min) {
    return Math.floor(container.clientWidth) || min;
  }

  function svg(container, width, height) {
    container.replaceChildren();
    const node = el("svg", { viewBox: `0 0 ${width} ${height}`, width, height, role: "img", class: "chart-svg" }, container);
    // Inline size beats the global icon rule (svg { width: 18px; height: 18px }).
    node.style.width = `${width}px`;
    node.style.height = `${height}px`;
    return node;
  }

  // A bar with rounded top corners (4px), square on the baseline.
  function barPath(x, y, w, h, r = 4) {
    if (h <= 0 || w <= 0) return "";
    r = Math.min(r, w / 2, h);
    return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`;
  }

  function legend(container, items) {
    const box = document.createElement("div");
    box.className = "chart-legend";
    for (const { name, color } of items) {
      const item = document.createElement("span");
      const swatch = document.createElement("i");
      swatch.style.background = color;
      item.append(swatch, document.createTextNode(name));
      box.appendChild(item);
    }
    container.appendChild(box);
  }

  function gridY(s, m, width, y, yMax, digits) {
    for (let i = 0; i <= 4; i++) {
      const v = (yMax * i) / 4;
      el("line", { x1: m.left, x2: width - m.right, y1: y(v), y2: y(v), stroke: i ? INK.grid : INK.axis }, s);
      text(s, m.left - 8, y(v) + 4, fmt(v, digits), { "text-anchor": "end" });
    }
  }

  // Vertical grouped bars: categories along x, one bar per series (values 0..yMax).
  function groupedBars(container, { categories, series, yMax = 1, digits = 2, height = 300 }) {
    const width = widthOf(container, 520);
    const groupW = (width - 60) / categories.length;
    const rotate = categories.some((c) => c.length * 7.2 > groupW - 6);
    const m = { top: 16, right: 12, bottom: rotate ? 78 : 40, left: 48 };
    const s = svg(container, width, height);
    const plotH = height - m.top - m.bottom;
    const y = (v) => m.top + plotH - (Math.max(0, v) / yMax) * plotH;
    gridY(s, m, width, y, yMax, yMax >= 10 ? 0 : 2);
    const band = (width - m.left - m.right) / categories.length;
    const barW = Math.min(28, (band - 20) / series.length);
    categories.forEach((category, ci) => {
      const start = m.left + ci * band + (band - series.length * barW) / 2;
      series.forEach((serie, si) => {
        const value = serie.values[ci];
        if (value === null || value === undefined) return;
        const path = el("path", { d: barPath(start + si * barW + 1, y(value), barW - 2, y(0) - y(value)), fill: SERIES[si] }, s);
        hover(path, [[category], ...series.map((o) => [o.name, fmt(o.values[ci], digits)])]);
      });
      const cx = m.left + ci * band + band / 2;
      const label = text(s, cx, y(0) + 20, category, { "text-anchor": rotate ? "end" : "middle", fill: INK.text });
      if (rotate) label.setAttribute("transform", `rotate(-28 ${cx} ${y(0) + 20})`);
    });
    if (series.length > 1) legend(container, series.map((sr, i) => ({ name: sr.name, color: SERIES[i] })));
  }

  // Horizontal bars, one series: label on the left, value after the bar.
  function hBars(container, { items, max = null, digits = 2, color = SERIES[0], unit = "" }) {
    const rowH = 30;
    const labelW = Math.min(300, 18 + 7.4 * Math.max(...items.map((i) => i.label.length), 4));
    const m = { top: 2, right: 70, bottom: 2, left: labelW };
    const width = widthOf(container, 380);
    const s = svg(container, width, m.top + m.bottom + items.length * rowH);
    const top = max ?? Math.max(...items.map((i) => i.value), 1e-9);
    const x = (v) => m.left + (Math.max(0, v) / top) * (width - m.left - m.right);
    items.forEach((item, i) => {
      const yy = m.top + i * rowH;
      text(s, m.left - 10, yy + rowH / 2 + 4.5, item.label, { "text-anchor": "end", fill: INK.text });
      const w = x(item.value) - m.left;
      const bar = el("rect", { x: m.left, y: yy + 8, width: Math.max(w, 2), height: rowH - 16, rx: 3, fill: item.color || color }, s);
      text(s, m.left + w + 8, yy + rowH / 2 + 4.5, `${fmt(item.value, digits)}${unit}`, { fill: INK.text });
      hover(bar, [[item.label], ...(item.tooltip || [["değer", `${fmt(item.value, digits)}${unit}`]])]);
    });
  }

  // Horizontal stacked bars of status counts (e.g. judge labels), one row per run.
  function statusStack(container, { rows, keys, labels }) {
    const rowH = 36;
    const labelW = Math.min(260, 18 + 7.4 * Math.max(...rows.map((r) => r.label.length), 4));
    const m = { top: 2, right: 12, bottom: 2, left: labelW };
    const width = widthOf(container, 380);
    const s = svg(container, width, m.top + m.bottom + rows.length * rowH);
    const total = Math.max(...rows.map((r) => keys.reduce((a, k) => a + (r.values[k] || 0), 0)), 1);
    const scale = (width - m.left - m.right) / total;
    rows.forEach((row, i) => {
      const yy = m.top + i * rowH;
      text(s, m.left - 10, yy + rowH / 2 + 4.5, row.label, { "text-anchor": "end", fill: INK.text });
      let x = m.left;
      for (const key of keys) {
        const count = row.values[key] || 0;
        if (!count) continue;
        const w = count * scale;
        const rect = el("rect", { x: x + 1, y: yy + 8, width: Math.max(w - 2, 2), height: rowH - 16, rx: 3, fill: STATUS[key] }, s);
        if (w > 26) text(s, x + w / 2, yy + rowH / 2 + 4.5, String(count), { "text-anchor": "middle", fill: INK.surface, "font-weight": 700 });
        hover(rect, [[row.label], [labels[key], String(count)]]);
        x += w;
      }
    });
    legend(container, keys.map((k) => ({ name: labels[k], color: STATUS[k] })));
  }

  // Scatter with numbered markers (identity never by colour alone) and a numbered legend.
  function scatter(container, { points, xLabel, yLabel, yMax = 1, xPad = 0.5 }) {
    const width = widthOf(container, 380), height = 320;
    const m = { top: 16, right: 24, bottom: 50, left: 60 };
    const s = svg(container, width, height);
    const xs = points.map((p) => p.x);
    const x0 = Math.max(0, Math.min(...xs) - xPad), x1 = Math.max(...xs) + xPad;
    const X = (v) => m.left + ((v - x0) / (x1 - x0 || 1)) * (width - m.left - m.right);
    const Y = (v) => m.top + (1 - v / yMax) * (height - m.top - m.bottom);
    gridY(s, m, width, Y, yMax, 2);
    for (let i = 0; i <= 4; i++) {
      const v = x0 + ((x1 - x0) * i) / 4;
      text(s, X(v), height - m.bottom + 20, fmt(v, 1), { "text-anchor": "middle" });
    }
    text(s, (width + m.left) / 2, height - 8, xLabel, { "text-anchor": "middle" });
    text(s, 16, (height - m.bottom) / 2, yLabel, { transform: `rotate(-90 16 ${(height - m.bottom) / 2})`, "text-anchor": "middle" });
    points.forEach((p, i) => {
      const color = SERIES[i % SERIES.length];
      const g = el("g", {}, s);
      el("circle", { cx: X(p.x), cy: Y(p.y), r: 12, fill: color, stroke: INK.surface, "stroke-width": 2 }, g);
      text(g, X(p.x), Y(p.y) + 4.5, String(i + 1), { "text-anchor": "middle", fill: INK.surface, "font-weight": 700 });
      hover(g, [[`${i + 1}. ${p.label}`], [yLabel, fmt(p.y)], [xLabel, fmt(p.x, 1)]]);
    });
    const list = document.createElement("ol");
    list.className = "chart-numbered";
    points.forEach((p, i) => {
      const item = document.createElement("li");
      const swatch = document.createElement("i");
      swatch.style.background = SERIES[i % SERIES.length];
      swatch.textContent = String(i + 1);
      const name = document.createElement("span");
      name.textContent = p.label;
      const value = document.createElement("strong");
      value.textContent = `${fmt(p.y)} · ${fmt(p.x, 1)} s`;
      item.append(swatch, name, value);
      list.appendChild(item);
    });
    container.appendChild(list);
  }

  // Lines over a shared numeric x axis; optional vertical marker (e.g. current threshold).
  function lines(container, { x, series, xLabel, yLabel, marker = null, digits = 2 }) {
    const width = widthOf(container, 380), height = 300;
    const m = { top: 22, right: 24, bottom: 50, left: 56 };
    const s = svg(container, width, height);
    const step = Math.max(1, Math.ceil(Math.max(1, ...series.flatMap((sr) => sr.values)) / 4));
    const yMax = step * 4;  // integer ticks
    const X = (v) => m.left + ((v - x[0]) / (x[x.length - 1] - x[0] || 1)) * (width - m.left - m.right);
    const Y = (v) => m.top + (1 - v / yMax) * (height - m.top - m.bottom);
    gridY(s, m, width, Y, yMax, 0);
    x.forEach((v, i) => {
      if (i % Math.ceil(x.length / 8) === 0) text(s, X(v), height - m.bottom + 20, fmt(v, digits), { "text-anchor": "middle" });
    });
    text(s, (width + m.left) / 2, height - 8, xLabel, { "text-anchor": "middle" });
    text(s, 16, (height - m.bottom) / 2, yLabel, { transform: `rotate(-90 16 ${(height - m.bottom) / 2})`, "text-anchor": "middle" });
    if (marker !== null) {
      el("line", { x1: X(marker), x2: X(marker), y1: m.top - 6, y2: height - m.bottom, stroke: INK.text, "stroke-dasharray": "4 3" }, s);
      text(s, X(marker) + 6, m.top + 6, `şu anki eşik ${fmt(marker, digits)}`, { fill: INK.text });
    }
    series.forEach((sr, si) => {
      el("path", { d: sr.values.map((v, i) => `${i ? "L" : "M"}${X(x[i])},${Y(v)}`).join(""), fill: "none", stroke: SERIES[si], "stroke-width": 2 }, s);
      sr.values.forEach((v, i) => {
        const dot = el("circle", { cx: X(x[i]), cy: Y(v), r: 4.5, fill: SERIES[si], stroke: INK.surface, "stroke-width": 2 }, s);
        hover(dot, [[`${xLabel} ${fmt(x[i], digits)}`], ...series.map((o) => [o.name, String(o.values[i])])]);
      });
    });
    legend(container, series.map((sr, i) => ({ name: sr.name, color: SERIES[i] })));
  }

  return { SERIES, STATUS, groupedBars, hBars, statusStack, scatter, lines, fmt };
})();
