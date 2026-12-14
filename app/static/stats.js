// Statistics view: every number is read from /api/stats, which reads results/ on the server,
// so new runs appear on refresh (and automatically every 30 s while the view is open).
// Server text is always inserted with textContent.

(() => {
  const $ = (id) => document.getElementById(id);
  const statsView = $("stats");
  const chatView = $("layout");
  const body = $("stats-body");
  const toc = $("stats-toc");
  const REFRESH_MS = 30000;
  const MAX_COMPARE = 4;
  const JUDGE = "qwen3.5-9b";

  let data = null;
  let timer = null;
  // Runs of the per-question comparison; "#stats&compare=id1,id2" preselects (shareable link).
  let compare = (new URLSearchParams(location.hash.slice(1).replace(/^stats&?/, "")).get("compare") || "")
    .split(",").filter(Boolean).slice(0, MAX_COMPARE);
  const ui = { showMatrixRuns: false, filter: "", matrix: null, matrixMetric: "hit@1", sweepRun: null };

  // --- helpers ---------------------------------------------------------------------------

  function h(tag, attrs = {}, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs)) {
      if (key === "class") node.className = value;
      else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else if (value !== null && value !== undefined && value !== false) node.setAttribute(key, value);
    }
    for (const child of children.flat()) {
      if (child === null || child === undefined) continue;
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
  }

  const fmt = Charts.fmt;
  const cellText = (v) => (typeof v === "number" ? fmt(v) : v === null || v === undefined ? "–" : String(v));
  const pct = (v) => (v === null || v === undefined ? "–" : `%${Math.round(v * 100)}`);
  const shortDate = (ts) => `${ts.slice(6, 8)}.${ts.slice(4, 6)} ${ts.slice(9, 11)}:${ts.slice(11, 13)}`;
  const matrixName = (r) => (r.matrix || "").replace(/^\d{8}-\d{6}_/, "");
  const runLabel = (r) => (r.matrix ? `${r.config} (${matrixName(r)})` : r.config);
  const judgeOf = (run) => (run.judges || {})[JUDGE] || null;
  const refusedText = (u) => (u ? `${Math.round(u.correct_abstention_rate * u.n)}/${u.n}` : "–");

  // Charts are drawn at the real pixel width of their box and redrawn whenever that width
  // changes: window resizes, but also the page scroll bar appearing after the first draw, which
  // used to leave charts 15 px wider than their box (with a horizontal scroll bar).
  const charts = [];
  let drawn = false;  // after the first full render, new charts (filter changes) draw at once
  const drawnWidth = new WeakMap();
  const observer = new ResizeObserver((entries) => {
    for (const entry of entries) {
      const box = entry.target;
      const width = Math.floor(box.clientWidth);
      if (!width || width === drawnWidth.get(box) || !box.isConnected) continue;
      drawnWidth.set(box, width);
      box._draw();
    }
  });
  function chart(parent, draw) {
    const box = h("div", { class: "chart" });
    parent.append(box);
    box._draw = () => { if (box.isConnected) draw(box); };
    charts.push(box._draw);
    observer.observe(box);
    if (drawn) draw(box);
    return box;
  }

  function section(id, title, subtitle) {
    const content = h("div", { class: "card-body" });
    body.append(h("section", { class: "card", id: `s-${id}` },
      h("header", { class: "card-head" }, h("h2", {}, title), subtitle ? h("p", {}, subtitle) : null),
      content));
    toc.append(h("a", {
      href: `#s-${id}`,
      onclick: (e) => { e.preventDefault(); $(`s-${id}`).scrollIntoView({ behavior: "smooth", block: "start" }); },
    }, title));
    return content;
  }

  // Sortable table. columns: {key, label, value(row), render(row)?, num?}
  function table(columns, rows, { sortKey = null, desc = true, wrap = false } = {}) {
    const state = { key: sortKey, desc };
    const box = h("div", { class: "table-wrap" });
    function draw() {
      const col = columns.find((c) => c.key === state.key);
      const sorted = col ? [...rows].sort((a, b) => {
        const va = col.value(a), vb = col.value(b);
        if (va === vb) return 0;
        if (va === null || va === undefined) return 1;
        if (vb === null || vb === undefined) return -1;
        return (va < vb ? -1 : 1) * (state.desc ? -1 : 1);
      }) : rows;
      const head = h("tr", {}, columns.map((c) => h("th", {
        class: [c.num ? "num" : "", c.key === state.key ? "sorted" : "", c.value ? "sortable" : ""].join(" "),
        onclick: c.value ? () => { state.desc = state.key === c.key ? !state.desc : true; state.key = c.key; draw(); } : null,
        title: c.value ? "Sıralamak için tıkla" : null,
      }, c.label, c.key === state.key ? h("span", { class: "sort-mark" }, state.desc ? "↓" : "↑") : null)));
      const bodyRows = sorted.map((row) => h("tr", {},
        columns.map((c) => h("td", { class: c.num ? "num" : "" }, c.render ? c.render(row) : cellText(c.value(row))))));
      box.replaceChildren(h("table", { class: wrap ? "data wrap" : "data" }, h("thead", {}, head), h("tbody", {}, bodyRows)));
    }
    draw();
    return box;
  }

  function miniStack(counts) {
    const total = (counts.correct || 0) + (counts.partial || 0) + (counts.incorrect || 0) || 1;
    const bar = h("span", { class: "mini-stack" });
    for (const key of ["correct", "partial", "incorrect"]) {
      if (counts[key]) bar.append(h("i", { style: `width:${(counts[key] / total) * 100}%;background:${Charts.STATUS[key]}` }));
    }
    return h("span", { class: "mini-wrap", title: `doğru ${counts.correct || 0} · kısmi ${counts.partial || 0} · yanlış ${counts.incorrect || 0}` },
      bar, h("small", {}, `${counts.correct || 0} / ${counts.partial || 0} / ${counts.incorrect || 0}`));
  }

  // --- sections ---------------------------------------------------------------------------

  function renderSummary() {
    const c = data.corpus, e = data.eval_set, s = c.settings;
    const pages = c.documents.reduce((a, d) => a + d.pages, 0);
    const finalAnswers = data.runs.find((r) => r.kind === "answers" && r.config === c.config);
    const story = data.story || { retrieval: [], answers: [] };
    const lastStep = story.retrieval.at(-1);
    const finalRetrieval = lastStep ? data.runs.find((r) => r.id === lastStep.run) : null;
    const judge = finalAnswers ? judgeOf(finalAnswers) : null;
    const tile = (label, value, note) => h("div", { class: "tile" },
      h("div", { class: "tile-label" }, label), h("div", { class: "tile-value" }, value),
      h("div", { class: "tile-note" }, note || " "));
    const target = section("summary", "Özet", `Varsayılan yapılandırma: ${c.config}`);
    target.append(h("div", { class: "tiles" },
      tile("Belge", String(c.documents.length), `${pages.toLocaleString("tr-TR")} sayfa`),
      tile("Chunk", c.chunks ? c.chunks.toLocaleString("tr-TR") : "–", `${s.chunking}${s.prepend_title ? " + belge başlığı" : ""}`),
      tile("Soru", String(e.total), `${e.answerable} cevaplanabilir · ${e.drafts.total} taslak incelemede`),
      tile("Hit@5", finalRetrieval ? fmt(finalRetrieval.overall["hit@5"]) : "–", finalRetrieval ? `MRR ${fmt(finalRetrieval.overall["mrr@10"])} · ${lastStep.label}` : null),
      tile("Doğru cevap (judge)", judge ? pct(judge.semantic_accuracy_all) : "–", judge ? `uydurma cümle ${pct(judge.hallucination_rate)}` : null),
      tile("Cevaplanamaz reddedilen", finalAnswers ? refusedText(finalAnswers.unanswerable) : "–", finalAnswers ? `ortalama ${fmt(finalAnswers.latency_s.total_mean, 1)} s / soru` : null)));
    const settings = {
      "Embedding": s.embedding,
      "Arama": `${s.retrieval}${s.dedup ? " + tekilleştirme" : ""}${s.reranking ? " + reranker" : ""}`,
      "LLM": s.llm,
      "Prompt": s.system_prompt,
      "Bağlam": `${s.top_k} chunk`,
      "Eşik (min_score)": String(s.min_score),
    };
    const grid = h("div", { class: "split" });
    grid.append(
      h("div", {}, h("h3", {}, "Yapılandırma"),
        h("dl", { class: "settings" }, Object.entries(settings).flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v)]))),
      h("div", {}, h("h3", {}, "Belgeler"), table([
        { key: "title", label: "Belge", value: (d) => d.title || d.file },
        { key: "pages", label: "Sayfa", num: true, value: (d) => d.pages, render: (d) => d.pages.toLocaleString("tr-TR") },
      ], c.documents, { sortKey: "pages", wrap: true })));
    target.append(grid);
  }

  function renderStory() {
    const story = data.story;
    if (!story || (!story.retrieval.length && !story.answers.length)) return;
    const byId = Object.fromEntries(data.runs.map((r) => [r.id, r]));
    const target = section("story", "Projenin gelişimi", "results/final/report_spec.yaml içindeki adımlar; aynı 35 soru.");
    if (story.notes) target.append(h("p", { class: "note" }, story.notes));
    if (story.retrieval.length) {
      const steps = story.retrieval.map((s) => ({ ...s, r: byId[s.run] }));
      target.append(h("h3", {}, "Retrieval: doğru sayfa ilk sıralarda mı?"));
      chart(target, (box) => Charts.groupedBars(box, {
        categories: steps.map((s) => s.label),
        series: [["hit@1", "Hit@1"], ["hit@5", "Hit@5"], ["mrr@10", "MRR"]]
          .map(([k, name]) => ({ name, values: steps.map((s) => s.r.overall[k]) })),
      }));
    }
    const steps = story.answers.map((s) => ({ ...s, r: byId[s.run] })).filter((s) => judgeOf(s.r));
    if (steps.length) {
      const grid = h("div", { class: "split" });
      target.append(grid);
      const left = h("div", {}, h("h3", {}, "Doğru cevap oranı ve süre"));
      const right = h("div", {}, h("h3", {}, "Judge etiketleri (25 cevaplanabilir soru)"));
      grid.append(left, right);
      chart(left, (box) => Charts.scatter(box, {
        points: steps.slice(-6).map((s) => ({ label: s.label, x: s.r.latency_s.total_mean, y: judgeOf(s.r).semantic_accuracy_all })),
        xLabel: "ortalama süre (s)", yLabel: "doğru cevap oranı",
      }));
      chart(right, (box) => Charts.statusStack(box, {
        rows: steps.map((s) => ({ label: s.label, values: { ...judgeOf(s.r).correctness } })),
        keys: ["correct", "partial", "incorrect"],
        labels: { correct: "doğru", partial: "kısmi", incorrect: "yanlış" },
      }));
    }
  }

  function renderRetrievalRuns() {
    const target = section("retrieval", "Retrieval çalıştırmaları",
      "Sadece arama: doğru sayfanın ilk k sonuçta olup olmadığı. Sütun başlığına tıklayarak sırala.");
    const holder = h("div");
    target.append(h("div", { class: "controls" },
      h("input", { type: "search", placeholder: "Config ara…", value: ui.filter, "aria-label": "Config ara", oninput: (e) => { ui.filter = e.target.value; draw(); } }),
      h("label", { class: "toggle" },
        h("input", { type: "checkbox", ...(ui.showMatrixRuns ? { checked: "" } : {}), onchange: (e) => { ui.showMatrixRuns = e.target.checked; draw(); } }),
        "Deney matrislerinin çalıştırmalarını da listele")), holder);
    function draw() {
      const rows = data.runs.filter((r) => r.kind === "retrieval" && (ui.showMatrixRuns || !r.matrix)
        && runLabel(r).toLowerCase().includes(ui.filter.toLowerCase()));
      holder.replaceChildren(table([
        { key: "config", label: "Config", value: runLabel, render: runLabel },
        { key: "ts", label: "Tarih", value: (r) => r.timestamp, render: (r) => shortDate(r.timestamp) },
        { key: "hit@1", label: "Hit@1", num: true, value: (r) => r.overall?.["hit@1"] ?? null },
        { key: "hit@3", label: "Hit@3", num: true, value: (r) => r.overall?.["hit@3"] ?? null },
        { key: "hit@5", label: "Hit@5", num: true, value: (r) => r.overall?.["hit@5"] ?? null },
        { key: "hit@10", label: "Hit@10", num: true, value: (r) => r.overall?.["hit@10"] ?? null },
        { key: "mrr", label: "MRR", num: true, value: (r) => r.overall?.["mrr@10"] ?? null },
        { key: "ms", label: "Süre (ms)", num: true, value: (r) => r.latency_ms, render: (r) => fmt(r.latency_ms, 0) },
      ], rows, { sortKey: "ts" }));
    }
    draw();
  }

  function renderAnswerRuns() {
    const runs = data.runs.filter((r) => r.kind === "answers");
    const target = section("answers", "Cevap çalıştırmaları",
      `Tam sistem (arama + LLM). "Judge" = ${JUDGE} ile cümle cümle değerlendirme; göreli bir göstergedir.`);
    target.append(table([
      { key: "config", label: "Config", value: (r) => r.config, render: (r) => r.config },
      { key: "ts", label: "Tarih", value: (r) => r.timestamp, render: (r) => shortDate(r.timestamp) },
      { key: "jc", label: "Doğru (judge)", num: true, value: (r) => judgeOf(r)?.semantic_accuracy_all ?? null },
      { key: "jd", label: "Doğru / kısmi / yanlış", render: (r) => { const j = judgeOf(r); return j ? miniStack(j.correctness) : "–"; } },
      { key: "hal", label: "Uydurma", num: true, value: (r) => judgeOf(r)?.hallucination_rate ?? null },
      { key: "cf", label: "Atıf doğruluğu", num: true, value: (r) => judgeOf(r)?.citation_faithfulness ?? null },
      { key: "un", label: "Cevaplanamaz red", num: true, value: (r) => r.unanswerable?.correct_abstention_rate ?? null, render: (r) => refusedText(r.unanswerable) },
      { key: "strict", label: "Kural doğru", num: true, value: (r) => r.answerable?.strict_accuracy ?? null },
      { key: "s", label: "Süre (s)", num: true, value: (r) => r.latency_s?.total_mean ?? null, render: (r) => fmt(r.latency_s?.total_mean, 1) },
    ], runs, { sortKey: "ts" }));
  }

  function renderMatrices() {
    if (!data.matrices.length) return;
    const target = section("matrix", "Deney matrisleri", "configs/matrix/*.yaml ile tüm kombinasyonların taranması (sadece retrieval).");
    if (!ui.matrix || !data.matrices.some((m) => m.id === ui.matrix)) ui.matrix = data.matrices[0].id;
    const metricNames = { "hit@1": "Hit@1", "hit@3": "Hit@3", "hit@5": "Hit@5", "hit@10": "Hit@10", "mrr@10": "MRR", latency_ms: "Süre (ms)" };
    const holder = h("div");
    target.append(h("div", { class: "controls" },
      h("label", { class: "field" }, h("span", {}, "Matris"), h("select", { onchange: (e) => { ui.matrix = e.target.value; draw(); } },
        data.matrices.map((m) => h("option", { value: m.id, ...(m.id === ui.matrix ? { selected: "" } : {}) }, `${m.name} · ${m.rows.length} config · ${shortDate(m.id.split("/").pop())}`)))),
      h("label", { class: "field" }, h("span", {}, "Metrik"), h("select", { onchange: (e) => { ui.matrixMetric = e.target.value; draw(); } },
        Object.entries(metricNames).map(([k, name]) => h("option", { value: k, ...(k === ui.matrixMetric ? { selected: "" } : {}) }, name))))), holder);
    function draw() {
      const m = data.matrices.find((x) => x.id === ui.matrix);
      const isTime = ui.matrixMetric === "latency_ms";
      holder.replaceChildren();
      chart(holder, (box) => Charts.hBars(box, {
        items: m.rows.map((r) => ({ label: r.config, value: r[ui.matrixMetric], tooltip: [[metricNames[ui.matrixMetric], fmt(r[ui.matrixMetric], isTime ? 0 : 2)], ["chunk", String(r.chunks ?? "–")]] })),
        max: isTime ? null : 1, digits: isTime ? 0 : 2, unit: isTime ? " ms" : "",
      }));
      const cols = ["hit@1", "hit@3", "hit@5", "hit@10", "mrr@10", "latency_ms"].filter((k) => k in (m.rows[0] || {}));
      holder.append(table([
        ...m.axes.map((a) => ({ key: a, label: a, value: (r) => r[a], render: (r) => String(r[a]) })),
        ...cols.map((k) => ({ key: k, label: metricNames[k], num: true, value: (r) => r[k], render: (r) => fmt(r[k], k === "latency_ms" ? 0 : 2) })),
      ], m.rows, { sortKey: "hit@1" }));
    }
    draw();
  }

  function renderAbstention() {
    const sweeps = data.runs.filter((r) => r.kind === "answers" && r.threshold && r.threshold.sweep);
    if (!sweeps.length && !data.gate_signals.length) return;
    const target = section("abstention", "\"Bilmiyorum\" analizi",
      "Katman 1: en iyi dense benzerlik eşiğin altındaysa LLM'e gitmeden reddedilir. Eşik yükseldikçe daha çok cevaplanamaz soru yakalanır ama cevaplanabilir sorular da kaybedilir.");
    if (sweeps.length) {
      if (!ui.sweepRun || !sweeps.some((r) => r.id === ui.sweepRun)) ui.sweepRun = sweeps[0].id;
      const holder = h("div");
      target.append(h("div", { class: "controls" }, h("label", { class: "field" }, h("span", {}, "Çalıştırma"),
        h("select", { onchange: (e) => { ui.sweepRun = e.target.value; draw(); } },
          sweeps.map((r) => h("option", { value: r.id, ...(r.id === ui.sweepRun ? { selected: "" } : {}) }, `${r.config} · ${shortDate(r.timestamp)}`))))), holder);
      function draw() {
        const run = sweeps.find((r) => r.id === ui.sweepRun);
        const sw = run.threshold.sweep;
        holder.replaceChildren();
        chart(holder, (box) => Charts.lines(box, {
          x: sw.map((p) => p.threshold),
          series: [
            { name: "kaybedilen cevaplanabilir soru", values: sw.map((p) => p.answerable_lost) },
            { name: "yakalanan cevaplanamaz soru", values: sw.map((p) => p.unanswerable_caught) },
          ],
          xLabel: "eşik (dense cosine)", yLabel: "soru sayısı", marker: run.threshold.current,
        }));
      }
      draw();
    }
    for (const report of data.gate_signals) {
      const rows = Object.entries(report.runs).flatMap(([run, signals]) =>
        Object.entries(signals).map(([signal, s]) => ({ run, signal, ...s })));
      target.append(h("h3", {}, "Hangi skor cevaplanamaz soruları daha iyi ayırıyor?"), table([
        { key: "run", label: "Çalıştırma", value: (r) => r.run, render: (r) => r.run },
        { key: "signal", label: "Skor", value: (r) => r.signal, render: (r) => r.signal },
        { key: "auc", label: "ROC-AUC", num: true, value: (r) => r.auc },
        { key: "lt", label: "Kayıpsız eşik", num: true, value: (r) => r.lossless_threshold, render: (r) => fmt(r.lossless_threshold, 3) },
        { key: "caught", label: "Yakalanan", num: true, value: (r) => r.unanswerable_caught_lossless, render: (r) => `${r.unanswerable_caught_lossless}/${r.unanswerable}` },
      ], rows, { sortKey: "auc" }));
    }
  }

  function renderComparison() {
    const target = section("compare", "Soru bazında karşılaştırma",
      "En fazla 4 çalıştırma seç; her soru için sonuçlar yan yana gelir. Bağlantı adres çubuğunda saklanır.");
    const pickers = h("div", { class: "pickers" });
    const result = h("div");
    target.append(pickers, result);
    const groups = [
      ["Cevap çalıştırmaları", data.runs.filter((r) => r.kind === "answers")],
      ["Retrieval çalıştırmaları", data.runs.filter((r) => r.kind === "retrieval" && !r.matrix)],
      ["Matris çalıştırmaları", data.runs.filter((r) => r.kind === "retrieval" && r.matrix)],
    ];
    for (let slot = 0; slot < MAX_COMPARE; slot++) {
      const select = h("select", { "aria-label": `${slot + 1}. çalıştırma`, onchange: (e) => {
        compare[slot] = e.target.value;
        compare = compare.filter(Boolean);
        syncHash();
        renderComparisonTable(result);
      } },
      h("option", { value: "" }, "— seçilmedi —"),
      groups.map(([label, runs]) => h("optgroup", { label }, runs.map((r) => h("option", {
        value: r.id, ...(compare[slot] === r.id ? { selected: "" } : {}),
      }, `${runLabel(r)} · ${shortDate(r.timestamp)}`)))));
      pickers.append(h("label", { class: "field" }, h("span", {}, `${slot + 1}. çalıştırma`), select));
    }
    renderComparisonTable(result);
  }

  async function renderComparisonTable(target) {
    const runs = compare.map((id) => data.runs.find((r) => r.id === id)).filter(Boolean);
    if (!runs.length) {
      target.replaceChildren(h("p", { class: "hint" }, "Örnek: 1. kutuda eski 'hybrid' cevap çalıştırmasını, 2. kutuda 'final_strict' çalıştırmasını seç."));
      return;
    }
    let records;
    try {
      records = await Promise.all(runs.map((r) => fetch(`/api/stats/run?run=${encodeURIComponent(r.id)}`).then((res) => (res.ok ? res.json() : []))));
    } catch { records = runs.map(() => []); }
    const byRun = records.map((list) => Object.fromEntries(list.map((q) => [q.id, q])));
    const ids = [...new Set(records.flat().map((q) => q.id))].sort();
    const cell = (run, q) => {
      if (!q) return h("td", { class: "cell-empty" }, "–");
      if (run.kind === "retrieval") {
        if (!q.answerable) return h("td", { class: "cell-empty", title: "cevaplanamaz soru: en iyi skor" }, fmt(q.top_score));
        const rank = q.rank;
        const level = rank === null ? "miss" : rank === 1 ? "1" : rank <= 3 ? "3" : rank <= 5 ? "5" : "10";
        return h("td", { class: `rank rank-${level}`, title: rank ? `doğru sayfa ${rank}. sırada` : "ilk 10'da yok" }, rank ? `${rank}.` : "yok");
      }
      if (q.abstained) {
        return q.answerable
          ? h("td", { class: "cell-status status-abstained", title: "cevaplanabilir soruyu reddetti" }, "reddetti")
          : h("td", { class: "cell-status status-correct" }, "✓ reddetti");
      }
      if (!q.answerable) return h("td", { class: "cell-status status-incorrect" }, "✗ cevapladı");
      const label = q.judge || (q.strict_correct ? "correct" : "partial");
      return h("td", { class: `cell-status status-${label}` }, { correct: "✓ doğru", partial: "~ kısmi", incorrect: "✗ yanlış" }[label] || label);
    };
    target.replaceChildren(
      h("div", { class: "table-wrap" }, h("table", { class: "data compare" },
        h("thead", {}, h("tr", {}, h("th", {}, "Soru"),
          runs.map((r) => h("th", { class: "run-head" }, h("div", {}, runLabel(r)), h("small", {}, `${r.kind === "answers" ? "cevap" : "retrieval"} · ${shortDate(r.timestamp)}`))))),
        h("tbody", {}, ids.map((qid) => {
          const any = byRun.map((m) => m[qid]).find(Boolean);
          return h("tr", {}, h("td", { class: "q", title: any?.question || "" }, h("span", { class: "qid" }, qid), any?.question || ""),
            runs.map((r, i) => cell(r, byRun[i][qid])));
        })))),
      h("p", { class: "hint" }, "Retrieval sütunları: doğru sayfanın sırası (koyu = daha iyi). Cevap sütunları: judge etiketi; cevaplanamaz sorularda reddetmek doğru davranıştır."));
  }

  function renderEvalSet() {
    const e = data.eval_set;
    const target = section("evalset", "Soru seti", `data/eval/questions.yaml: ${e.total} soru (${e.answerable} cevaplanabilir) · data/eval/drafts: ${e.drafts.total} taslak`);
    const grid = h("div", { class: "split" });
    target.append(grid);
    const counts = (title, obj, color) => {
      const box = h("div", {}, h("h3", {}, title));
      grid.append(box);
      const items = Object.entries(obj).sort((a, b) => b[1] - a[1]).map(([label, value]) => ({ label: label || "–", value }));
      if (items.length) chart(box, (c) => Charts.hBars(c, { items, digits: 0, color }));
      else box.append(h("p", { class: "hint" }, "yok"));
    };
    counts("Setteki soru türleri", e.types, Charts.SERIES[0]);
    counts("Taslak soru türleri", e.drafts.types, Charts.SERIES[1]);
    counts("Taslak etiketleri", e.drafts.tags, Charts.SERIES[2]);
    counts("Taslak inceleme durumu", e.drafts.review, Charts.SERIES[3]);
  }

  // --- loading and view switching ---------------------------------------------------------

  function renderAll() {
    const scroll = statsView.scrollTop;
    charts.length = 0;
    drawn = false;
    body.replaceChildren();
    toc.replaceChildren();
    renderSummary();
    renderStory();
    renderRetrievalRuns();
    renderAnswerRuns();
    renderMatrices();
    renderAbstention();
    renderComparison();
    renderEvalSet();
    charts.forEach((draw) => draw());
    drawn = true;
    statsView.scrollTop = scroll;
  }

  async function load() {
    const sub = $("stats-sub");
    try {
      const res = await fetch("/api/stats", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      data = await res.json();
    } catch (err) {
      sub.textContent = `Sonuçlar okunamadı: ${err.message}`;
      return;
    }
    renderAll();
    const nRetrieval = data.runs.filter((r) => r.kind === "retrieval").length;
    sub.textContent = `${data.runs.length} çalıştırma (${nRetrieval} retrieval, ${data.runs.length - nRetrieval} cevap) · ${data.matrices.length} deney matrisi · results/ klasöründen canlı`;
    $("stats-updated").textContent = `güncellendi ${new Date().toLocaleTimeString("tr-TR", { hour: "2-digit", minute: "2-digit" })}`;
  }


  function syncHash(stats = !statsView.hidden) {
    const ids = compare.length ? `&compare=${compare.map(encodeURIComponent).join(",")}` : "";
    // window.history: app.js declares a global `history` (the chat turns).
    window.history.replaceState(null, "", stats ? `#stats${ids}` : location.pathname);
  }

  function show(view) {
    const stats = view === "stats";
    statsView.hidden = !stats;
    chatView.hidden = stats;
    for (const button of document.querySelectorAll(".rail-button")) {
      const active = button.dataset.view === view;
      button.classList.toggle("active", active);
      button.setAttribute("aria-pressed", String(active));
    }
    clearInterval(timer);
    if (stats) {
      load();
      timer = setInterval(() => { if (!document.hidden) load(); }, REFRESH_MS);
    }
    syncHash(stats);
  }

  for (const button of document.querySelectorAll(".rail-button")) {
    button.addEventListener("click", () => show(button.dataset.view));
  }
  $("stats-refresh").addEventListener("click", load);
  show(location.hash.startsWith("#stats") ? "stats" : "chat");
})();
