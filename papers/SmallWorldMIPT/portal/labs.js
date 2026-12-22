/* Interactive educational laboratories for arXiv:2611.31224.
 * Pure SVG + DOM, zero external CDN dependencies, driven by real CSV data in window.SWMIPT_CATALOG.labs.
 */
(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  function el(tag, attrs, parent) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        node.setAttribute(k, String(v));
      }
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  function svgText(parent, x, y, text, opts) {
    const t = el(
      "text",
      Object.assign({ x, y, "font-family": "system-ui, -apple-system, sans-serif", "font-size": 11, fill: "#16202c" }, opts || {}),
      parent
    );
    t.textContent = text;
    return t;
  }

  function svgPillLabel(parent, x, y, text, opts) {
    const o = Object.assign({ bg: "rgba(255,255,255,0.92)", border: "none", fill: "#16202c", "font-size": 9.3, "font-weight": 700, padX: 4, padY: 2.5, anchor: "middle" }, opts || {});
    const estW = Math.max(18, text.length * (o["font-size"] * 0.56)) + o.padX * 2;
    const h = o["font-size"] + o.padY * 2;
    const rx = o.anchor === "end" ? x - estW + o.padX : o.anchor === "start" ? x - o.padX : x - estW / 2;
    el("rect", { x: rx.toFixed(1), y: (y - o["font-size"] + 1 - o.padY).toFixed(1), width: estW.toFixed(1), height: h.toFixed(1), rx: 3, fill: o.bg, stroke: o.border, "stroke-width": o.border === "none" ? 0 : 0.8 }, parent);
    return svgText(parent, x, y, text, { "text-anchor": o.anchor, "font-size": o["font-size"], "font-weight": o["font-weight"], fill: o.fill });
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function supNum(exp) {
    const map = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };
    return String(exp).split("").map((c) => map[c] || c).join("");
  }

  function fmtSci(v) {
    if (!Number.isFinite(v)) return "—";
    if (v === 0) return "0";
    const exp = Math.floor(Math.log10(Math.abs(v)));
    const mant = v / Math.pow(10, exp);
    if (exp >= -2 && exp <= 1) return v.toPrecision(3);
    return `${mant.toFixed(2)}×10${supNum(exp)}`;
  }

  function meanShortestPath(n, edges) {
    const adj = Array.from({ length: n }, () => []);
    for (const [u, v] of edges) {
      adj[u].push(v);
      adj[v].push(u);
    }
    let sum = 0;
    let pairs = 0;
    for (let s = 0; s < n; s++) {
      const dist = new Int16Array(n).fill(-1);
      dist[s] = 0;
      const q = [s];
      let head = 0;
      while (head < q.length) {
        const u = q[head++];
        for (const w of adj[u]) {
          if (dist[w] === -1) {
            dist[w] = dist[u] + 1;
            q.push(w);
            sum += dist[w];
            pairs += 1;
          }
        }
      }
    }
    return pairs > 0 ? sum / pairs : NaN;
  }

  function clusteringCoeff(n, edges) {
    const adj = Array.from({ length: n }, () => new Set());
    for (const [u, v] of edges) {
      adj[u].add(v);
      adj[v].add(u);
    }
    let total = 0;
    for (let i = 0; i < n; i++) {
      const nb = Array.from(adj[i]);
      const d = nb.length;
      if (d < 2) continue;
      let tri = 0;
      for (let a = 0; a < d; a++) {
        for (let b = a + 1; b < d; b++) {
          if (adj[nb[a]].has(nb[b])) tri++;
        }
      }
      total += (2 * tri) / (d * (d - 1));
    }
    return total / n;
  }

  function makeRng(seed) {
    let s = seed >>> 0;
    return () => {
      s = (s + 0x6d2b79f5) >>> 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function buildDemoWS(n, beta) {
    // Vertex-major order matching ws-range2-vertex-major/2
    const ring = [];
    for (let i = 0; i < n; i++) {
      for (let j = 1; j <= 2; j++) ring.push([i, (i + j) % n]);
    }
    const adj = Array.from({ length: n }, () => new Set());
    for (const [a, b] of ring) {
      adj[a].add(b);
      adj[b].add(a);
    }
    const rewiredSet = new Set();
    const rng = makeRng(20261020);
    for (const [a, b] of ring) {
      if (rng() < beta && adj[a].size < n - 1) {
        let w = a;
        let guard = 0;
        while ((w === a || adj[a].has(w)) && guard < 200) {
          w = Math.floor(rng() * n);
          guard++;
        }
        if (w !== a && !adj[a].has(w)) {
          adj[a].delete(b);
          adj[b].delete(a);
          adj[a].add(w);
          adj[w].add(a);
          rewiredSet.add(a < w ? `${a}-${w}` : `${w}-${a}`);
        }
      }
    }
    const out = [];
    for (let a = 0; a < n; a++) {
      for (const b of adj[a]) {
        if (a < b) out.push([a, b, rewiredSet.has(`${a}-${b}`) ? 1 : 0]);
      }
    }
    return out;
  }

  // ---- Lab 1: Small-World Graph Explorer ----
  function initLab1(labs) {
    const svg = document.getElementById("lab1-svg");
    const slider = document.getElementById("lab1-theta");
    const valEl = document.getElementById("lab1-theta-val");
    const statsEl = document.getElementById("lab1-stats");
    const presets = document.querySelectorAll("[data-lab1-beta]");
    if (!svg || !slider) return;

    const exactBetas = ["0", "0.1", "0.4", "1"];

    function setActivePreset(exactKey) {
      presets.forEach((btn) => btn.classList.toggle("active", exactKey !== undefined && btn.getAttribute("data-lab1-beta") === exactKey));
    }

    function drawForBeta(beta) {
      const exactKey = exactBetas.find((k) => Math.abs(parseFloat(k) - beta) < 5e-4);
      const edges = exactKey && labs.fig1a_edges[exactKey] ? labs.fig1a_edges[exactKey] : buildDemoWS(16, beta);
      const isPaper = Boolean(exactKey && labs.fig1a_edges[exactKey]);
      const betaShown = exactKey ? parseFloat(exactKey) : beta;
      const n = 16;
      const cx = 170;
      const cy = 152;
      const r = 112;

      setActivePreset(exactKey);
      clear(svg);
      svg.setAttribute("viewBox", "0 0 340 308");
      el("circle", { cx, cy, r, fill: "none", stroke: "#e5ebf2", "stroke-width": 1, "stroke-dasharray": "3 3" }, svg);

      let rewiredCount = 0;
      for (const [u, v, isRewired] of edges) {
        if (isRewired) rewiredCount++;
        const a1 = (u / n) * Math.PI * 2 - Math.PI / 2;
        const a2 = (v / n) * Math.PI * 2 - Math.PI / 2;
        const x1 = cx + r * Math.cos(a1);
        const y1 = cy + r * Math.sin(a1);
        const x2 = cx + r * Math.cos(a2);
        const y2 = cy + r * Math.sin(a2);
        const ringDist = Math.min(Math.abs(u - v), n - Math.abs(u - v));
        const mx = (x1 + x2) / 2;
        const my = (y1 + y2) / 2;
        const stroke = isRewired ? "#b33b44" : "#185ba8";
        const sw = isRewired ? 1.9 : 1.5;
        if (ringDist === 1) {
          el("line", { x1, y1, x2, y2, stroke, "stroke-width": sw, opacity: 0.9 }, svg);
        } else if (ringDist === 2) {
          const px = mx + (cx - mx) * 0.24;
          const py = my + (cy - my) * 0.24;
          el("path", { d: `M ${x1.toFixed(1)} ${y1.toFixed(1)} Q ${px.toFixed(1)} ${py.toFixed(1)} ${x2.toFixed(1)} ${y2.toFixed(1)}`, fill: "none", stroke, "stroke-width": sw, opacity: 0.85 }, svg);
        } else {
          const px = cx + (mx - cx) * 0.35;
          const py = cy + (my - cy) * 0.35;
          el("path", { d: `M ${x1.toFixed(1)} ${y1.toFixed(1)} Q ${px.toFixed(1)} ${py.toFixed(1)} ${x2.toFixed(1)} ${y2.toFixed(1)}`, fill: "none", stroke, "stroke-width": sw, opacity: 0.82 }, svg);
        }
      }

      for (let i = 0; i < n; i++) {
        const ang = (i / n) * Math.PI * 2 - Math.PI / 2;
        const x = cx + r * Math.cos(ang);
        const y = cy + r * Math.sin(ang);
        const lx = cx + (r + 17) * Math.cos(ang);
        const ly = cy + (r + 17) * Math.sin(ang) + 3.5;
        el("circle", { cx: x, cy: y, r: 5, fill: "#16202c", stroke: "#ffffff", "stroke-width": 1.4 }, svg);
        svgText(svg, lx, ly, String(i), { "text-anchor": "middle", "font-size": 9.5, fill: "#4b5c6e" });
      }

      const theta = Math.asin(Math.sqrt(Math.max(0, Math.min(1, betaShown))));
      svgText(svg, 170, 296, isPaper ? `Exact Fig. 1(a) graph: W(16, β = ${exactKey})` : `Preview draw: W(16, β = ${betaShown.toFixed(3)})`, {
        "text-anchor": "middle",
        "font-size": 10.2,
        fill: "#4b5c6e",
      });

      const L = meanShortestPath(n, edges);
      const C = clusteringCoeff(n, edges);
      valEl.textContent = `θ = ${(theta / Math.PI).toFixed(2)}π · β = ${betaShown.toFixed(2)}`;
      statsEl.innerHTML = [
        `<span class="stat-chip">angle θ: <strong>${theta.toFixed(3)} rad</strong></span>`,
        `<span class="stat-chip">rewired bonds: <strong>${rewiredCount} / 32</strong></span>`,
        `<span class="stat-chip">mean path L: <strong>${Number.isFinite(L) ? L.toFixed(2) : "∞"}</strong></span>`,
        `<span class="stat-chip">clustering C: <strong>${C.toFixed(2)}</strong></span>`,
      ].join("");
    }

    const initFrac = Math.asin(Math.sqrt(0.1)) / (Math.PI / 2);
    slider.value = String(initFrac);
    slider.addEventListener("input", () => {
      const th = parseFloat(slider.value) * (Math.PI / 2);
      drawForBeta(Math.sin(th) ** 2);
    });
    presets.forEach((btn) => {
      btn.addEventListener("click", () => {
        const b = parseFloat(btn.getAttribute("data-lab1-beta"));
        slider.value = String(Math.asin(Math.sqrt(b)) / (Math.PI / 2));
        drawForBeta(b);
      });
    });
    drawForBeta(0.1);
  }

  // ---- Lab 2A: Interactive Monitored Circuit Schematic (Fig. 1b) ----
  function initLab2Circuit() {
    const svg = document.getElementById("lab2-circuit-svg");
    const pSlider = document.getElementById("lab2-p");
    const pVal = document.getElementById("lab2-p-val");
    if (!svg || !pSlider) return;

    const qCount = 6;
    const layers = 4;
    const yStart = 28;
    const yGap = 24;
    const xStart = 72;
    const layerW = 80;
    const W = 415;
    const H = 192;

    // Fixed gate pairs + deterministic measurement thresholds for smooth p scrubbing
    const gates = [
      [[0, 1], [2, 3], [4, 5]],
      [[0, 3], [1, 4], [2, 5]],
      [[1, 2], [3, 4], [0, 5]],
      [[0, 2], [1, 5], [3, 4]],
    ];
    const rng = makeRng(2026102039);
    const thresholds = Array.from({ length: layers }, () => Array.from({ length: qCount }, () => rng()));

    function draw(p) {
      pVal.textContent = `p = ${p.toFixed(2)}`;
      clear(svg);
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

      // Reference vault R at left
      el("rect", { x: 10, y: 16, width: 32, height: qCount * yGap - 4, rx: 6, fill: "#e8f1fb", stroke: "#185ba8", "stroke-width": 1.3 }, svg);
      svgText(svg, 26, 12, "R", { "text-anchor": "middle", "font-size": 10.5, "font-weight": 700, fill: "#185ba8" });

      // Qubit wires + Bell pairs
      for (let q = 0; q < qCount; q++) {
        const y = yStart + q * yGap;
        el("circle", { cx: 26, cy: y, r: 4.5, fill: "#185ba8" }, svg);
        el("path", { d: `M 31 ${y} L ${xStart - 16} ${y}`, stroke: "#185ba8", "stroke-width": 1.4, "stroke-dasharray": "3 2" }, svg);
        el("line", { x1: xStart - 16, y1: y, x2: W - 18, y2: y, stroke: "#64748b", "stroke-width": 1.2 }, svg);
        svgText(svg, 56, y - 5, `q${q}`, { "text-anchor": "middle", "font-size": 8.4, fill: "#4b5c6e" });
      }
      svgText(svg, 46, H - 10, "Bell pairs", { "text-anchor": "middle", "font-size": 8.4, fill: "#185ba8" });

      let measCount = 0;
      for (let t = 0; t < layers; t++) {
        const lx = xStart + t * layerW;
        svgText(svg, lx + 30, 12, `Layer ${t + 1}`, { "text-anchor": "middle", "font-size": 8.8, "font-weight": 600, fill: "#4b5c6e" });
        // Draw 2-qubit Clifford gates on bonds
        gates[t].forEach(([a, b], gi) => {
          const gx = lx + 8 + gi * 13;
          const ya = yStart + a * yGap;
          const yb = yStart + b * yGap;
          const isLong = Math.abs(a - b) > 1;
          const col = isLong ? "#b33b44" : "#185ba8";
          el("line", { x1: gx, y1: ya, x2: gx, y2: yb, stroke: col, "stroke-width": 2.1 }, svg);
          el("rect", { x: gx - 4.5, y: ya - 4.5, width: 9, height: 9, rx: 2, fill: col }, svg);
          el("rect", { x: gx - 4.5, y: yb - 4.5, width: 9, height: 9, rx: 2, fill: col }, svg);
        });
        // Draw Z measurements (nested: raising p only adds red crosses)
        const mx = lx + 56;
        for (let q = 0; q < qCount; q++) {
          if (thresholds[t][q] < p) {
            measCount++;
            const y = yStart + q * yGap;
            el("circle", { cx: mx, cy: y, r: 6.2, fill: "#fbecee", stroke: "#b33b44", "stroke-width": 1.3 }, svg);
            svgText(svg, mx, y + 3.2, "Z", { "text-anchor": "middle", "font-size": 8.2, "font-weight": 700, fill: "#b33b44" });
          }
        }
      }

      svgText(svg, W / 2 + 24, H - 10, `Blue: local gates  ·  Red: shortcut gates  ·  Z: ${measCount}/${qCount * layers} measured`, {
        "text-anchor": "middle",
        "font-size": 8.5,
        fill: "#4b5c6e",
      });
    }

    pSlider.addEventListener("input", () => draw(parseFloat(pSlider.value)));
    draw(parseFloat(pSlider.value));
  }

  // ---- Lab 2B: Phase Diagram Explorer (Real Fig. 1(c) data) ----
  function initLab2Map(labs) {
    const svg = document.getElementById("lab2-svg");
    const readout = document.getElementById("lab2-readout");
    if (!svg || !labs.fig1c_map) return;

    const W = 448;
    const H = 304;
    const pad = { l: 50, r: 66, t: 24, b: 42 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;

    const rates = labs.fig1c_map.rates;
    const depths = labs.fig1c_map.depths;
    const pMin = Math.log10(0.05);
    const pMax = Math.log10(0.95);
    const tMin = Math.log10(1);
    const tMax = Math.log10(4096);

    const xOf = (p) => pad.l + ((Math.log10(p) - pMin) / (pMax - pMin)) * pw;
    const yOf = (t) => pad.t + ph - ((Math.log10(t) - tMin) / (tMax - tMin)) * ph;

    function colorScale(d) {
      const u = Math.max(0, Math.min(1, Math.log(d) / Math.log(88)));
      const stops = [[24, 52, 94], [33, 113, 168], [45, 164, 161], [135, 198, 120], [242, 208, 76]];
      const idx = u * (stops.length - 1);
      const i0 = Math.floor(idx);
      const i1 = Math.min(stops.length - 1, i0 + 1);
      const f = idx - i0;
      return `rgb(${Math.round(stops[i0][0] + f * (stops[i1][0] - stops[i0][0]))},${Math.round(stops[i0][1] + f * (stops[i1][1] - stops[i0][1]))},${Math.round(stops[i0][2] + f * (stops[i1][2] - stops[i0][2]))})`;
    }

    clear(svg);
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

    const defs = el("defs", {}, svg);
    const pat = el("pattern", { id: "purified-hatch", width: 6, height: 6, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" }, defs);
    el("line", { x1: 0, y1: 0, x2: 0, y2: 6, stroke: "#8c8c8c", "stroke-width": 1.1 }, pat);
    el("rect", { x: pad.l, y: pad.t, width: pw, height: ph, fill: "#d2d2d2" }, svg);
    el("rect", { x: pad.l, y: pad.t, width: pw, height: ph, fill: "url(#purified-hatch)" }, svg);

    const cellLookup = new Map();
    const rLog = rates.map((r) => Math.log10(r));
    const tLog = depths.map((t) => Math.log10(t));
    const edgeOf = (arr, i, minB, maxB) => [i === 0 ? minB : (arr[i - 1] + arr[i]) / 2, i === arr.length - 1 ? maxB : (arr[i] + arr[i + 1]) / 2];
    const rIdx = new Map(rates.map((r, i) => [r, i]));
    const tIdx = new Map(depths.map((t, i) => [t, i]));

    for (const [p, t, alive, d] of labs.fig1c_map.cells) {
      cellLookup.set(`${p}|${t}`, { alive, d });
      if (d === null || alive < 0.1) continue;
      const [plo, phi] = edgeOf(rLog, rIdx.get(p), pMin, pMax);
      const [tlo, thi] = edgeOf(tLog, tIdx.get(t), tMin, tMax);
      const x = pad.l + ((plo - pMin) / (pMax - pMin)) * pw;
      const w = ((phi - plo) / (pMax - pMin)) * pw + 0.5;
      const y = pad.t + ph - ((thi - tMin) / (tMax - tMin)) * ph;
      const h = ((thi - tlo) / (tMax - tMin)) * ph + 0.5;
      const rect = el("rect", { x: x.toFixed(1), y: y.toFixed(1), width: w.toFixed(1), height: h.toFixed(1), fill: colorScale(d) }, svg);
      rect.addEventListener("mouseenter", () => {
        const regime = d <= 1.05 ? "Mostly exposed (⟨d_cont | k > 0⟩ ≈ 1)" : "Encoded";
        readout.textContent = `p = ${p.toFixed(2)}, T = ${t} layers · alive = ${(alive * 100).toFixed(1)}% · ⟨d_cont | k > 0⟩ = ${d.toFixed(2)} — ${regime}`;
      });
    }

    svg.addEventListener("mousemove", (ev) => {
      const pt = svg.getBoundingClientRect();
      const sx = ((ev.clientX - pt.left) / pt.width) * W;
      const sy = ((ev.clientY - pt.top) / pt.height) * H;
      if (sx < pad.l || sx > pad.l + pw || sy < pad.t || sy > pad.t + ph) return;
      const pVal = Math.pow(10, pMin + ((sx - pad.l) / pw) * (pMax - pMin));
      const tVal = Math.pow(10, tMin + ((pad.t + ph - sy) / ph) * (tMax - tMin));
      let bestR = rates[0];
      let bestT = depths[0];
      for (const r of rates) if (Math.abs(r - pVal) < Math.abs(bestR - pVal)) bestR = r;
      for (const t of depths) if (Math.abs(Math.log(t) - Math.log(tVal)) < Math.abs(Math.log(bestT) - Math.log(tVal))) bestT = t;
      const hit = cellLookup.get(`${bestR}|${bestT}`);
      if (hit && hit.alive < 0.1) {
        readout.textContent = `p = ${bestR.toFixed(2)}, T = ${bestT} layers · alive = ${(hit.alive * 100).toFixed(1)}% (<10% keep a code — Purified)`;
      }
    });

    // T_enc curve
    const tcPts = labs.fig1c_curves.filter((r) => r.T_c !== null && r.p >= 0.05 && r.p <= 0.37);
    if (tcPts.length) {
      el("path", { d: tcPts.map((r, i) => `${i === 0 ? "M" : "L"} ${xOf(r.p).toFixed(1)} ${yOf(r.T_c).toFixed(1)}`).join(" "), fill: "none", stroke: "#5eead4", "stroke-width": 2.4 }, svg);
    }

    // med tau_1 curve
    const t1Pts = labs.fig1c_curves.filter((r) => r.tau1 !== null && r.p >= 0.25 && r.p <= 0.95);
    if (t1Pts.length) {
      const edge = labs.fig1c_tau1_edge;
      let dStr = edge && edge.p ? `M ${xOf(edge.p).toFixed(1)} ${yOf(edge.T).toFixed(1)} ` : "";
      dStr += t1Pts.map((r, i) => `${i === 0 && !(edge && edge.p) ? "M" : "L"} ${xOf(r.p).toFixed(1)} ${yOf(r.tau1).toFixed(1)}`).join(" ");
      el("path", { d: dStr, fill: "none", stroke: "#1f2937", "stroke-width": 3.5 }, svg);
      el("path", { d: dStr, fill: "none", stroke: "#ffffff", "stroke-width": 1.6 }, svg);
    }

    // p_c vertical line & non-overlapping pill labels
    const pc = labs.fig1c_pc.p_c || 0.3759;
    el("line", { x1: xOf(pc), y1: pad.t, x2: xOf(pc), y2: pad.t + ph, stroke: "#ec4899", "stroke-width": 2, "stroke-dasharray": "6 3 2 3" }, svg);
    svgPillLabel(svg, xOf(pc) - 6, pad.t + ph - 10, "p_c = 0.376", { anchor: "end", fill: "#be185d", bg: "rgba(255,255,255,0.93)", border: "#f9a8d4", "font-size": 8.9 });
    svgPillLabel(svg, xOf(0.115), yOf(4.2), "Exposed", { fill: "#102a43", bg: "rgba(255,255,255,0.88)", "font-size": 9.3 });
    svgPillLabel(svg, xOf(0.115), yOf(420), "Encoded", { fill: "#0f3f3c", bg: "rgba(255,255,255,0.86)", "font-size": 9.3 });
    svgPillLabel(svg, xOf(0.62), yOf(420), "Purified (<10% alive)", { fill: "#334155", bg: "rgba(255,255,255,0.94)", border: "#cbd5e1", "font-size": 8.7 });
    svgPillLabel(svg, xOf(0.115), yOf(27), "T_enc", { fill: "#0f766e", bg: "rgba(255,255,255,0.92)", border: "#5eead4", "font-size": 8.5 });
    svgPillLabel(svg, xOf(0.57), yOf(18), "med τ₁ (k ≤ 1)", { fill: "#1f2937", bg: "rgba(255,255,255,0.94)", border: "#475569", "font-size": 8.4 });

    el("rect", { x: pad.l, y: pad.t, width: pw, height: ph, fill: "none", stroke: "#334155", "stroke-width": 1 }, svg);
    for (const pt of [0.05, 0.1, 0.2, 0.5, 0.9]) {
      const x = xOf(pt);
      el("line", { x1: x, y1: pad.t + ph, x2: x, y2: pad.t + ph + 4, stroke: "#334155" }, svg);
      svgText(svg, x, pad.t + ph + 16, String(pt), { "text-anchor": "middle", "font-size": 9.4, fill: "#4b5c6e" });
    }
    for (const tt of [1, 4, 16, 64, 256, 1024, 4096]) {
      const y = yOf(tt);
      el("line", { x1: pad.l - 4, y1: y, x2: pad.l, y2: y, stroke: "#334155" }, svg);
      svgText(svg, pad.l - 7, y + 3, String(tt), { "text-anchor": "end", "font-size": 9.4, fill: "#4b5c6e" });
    }
    svgText(svg, pad.l + pw / 2, H - 8, "Measurement rate p (log scale)", { "text-anchor": "middle", "font-size": 10.2, fill: "#16202c" });
    const ylab = svgText(svg, 13, pad.t + ph / 2, "Circuit depth T (layers, log scale)", { "text-anchor": "middle", "font-size": 10.2, fill: "#16202c" });
    ylab.setAttribute("transform", `rotate(-90 13 ${pad.t + ph / 2})`);
    svgText(svg, pad.l, 14, "n = 256, β = 1  (real fig1c_map.csv data)", { "font-size": 10, "font-weight": 600, fill: "#4b5c6e" });

    // Colorbar
    const cbx = pad.l + pw + 12;
    const cbw = 12;
    const grad = el("linearGradient", { id: "dcont-grad", x1: 0, y1: 1, x2: 0, y2: 0 }, defs);
    for (const [off, val] of [[0, 1], [0.25, 3], [0.5, 9.4], [0.75, 29], [1, 88]]) {
      el("stop", { offset: `${off * 100}%`, "stop-color": colorScale(val) }, grad);
    }
    el("rect", { x: cbx, y: pad.t, width: cbw, height: ph, fill: "url(#dcont-grad)", stroke: "#334155", "stroke-width": 0.7 }, svg);
    svgText(svg, cbx + cbw + 4, pad.t + 8, "87.5", { "font-size": 8.5, fill: "#4b5c6e" });
    svgText(svg, cbx + cbw + 4, pad.t + ph / 2 + 3, "9", { "font-size": 8.5, fill: "#4b5c6e" });
    svgText(svg, cbx + cbw + 4, pad.t + ph, "1", { "font-size": 8.5, fill: "#4b5c6e" });
    svgText(svg, cbx + 6, pad.t - 6, "d_cont", { "text-anchor": "middle", "font-size": 8.5, "font-weight": 600, fill: "#4b5c6e" });
  }

  // ---- Lab 3: I(A:R)/(2k), Domain Wall, Fig. 2(a) Rate-Distance, Fig. 2(c) D(β, 0.1, n) ----
  function initLab3(labs) {
    const svgCurve = document.getElementById("lab3-svg");
    const svgWall = document.getElementById("lab3-wall-svg");
    const svgRD = document.getElementById("lab3-rd-svg");
    const svgD = document.getElementById("lab3-d-svg");
    const slider = document.getElementById("lab3-arc");
    const valEl = document.getElementById("lab3-arc-val");
    const statsEl = document.getElementById("lab3-stats");
    const btnMain = document.getElementById("lab3-rd-main");
    const btnInset = document.getElementById("lab3-rd-inset");
    if (!svgCurve || !svgWall || !slider) return;

    const c0 = labs.fig2b.curves["b0_n256"] || [];
    const c1 = labs.fig2b.curves["b1_n256"] || [];
    const o0 = labs.fig2b.onsets.find((o) => o.beta === 0 && o.n === 256);
    const o1 = labs.fig2b.onsets.find((o) => o.beta === 1 && o.n === 256);
    const angleColors = { "0": "#2079e0", "10": "#656ee6", "13": "#9063df", "18": "#b259cc", "23": "#ce51ae", "30": "#e34c87", "49": "#ef4f5a" };

    function interp(pts, x) {
      if (!pts.length) return 0;
      if (x <= pts[0][0]) return pts[0][1];
      for (let i = 1; i < pts.length; i++) {
        if (x <= pts[i][0]) {
          const f = (x - pts[i - 1][0]) / (pts[i][0] - pts[i - 1][0] || 1);
          return pts[i - 1][1] + f * (pts[i][1] - pts[i - 1][1]);
        }
      }
      return pts[pts.length - 1][1];
    }

    function renderArc(frac) {
      const i0 = interp(c0, frac);
      const i1 = interp(c1, frac);
      valEl.textContent = `|A|/n = ${frac.toFixed(2)}`;

      const W = 408;
      const H = 228;
      const pad = { l: 48, r: 16, t: 18, b: 38 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;
      const xOf = (x) => pad.l + (x / 0.5) * pw;
      const yOf = (y) => pad.t + ph - (y / 0.5) * ph;

      clear(svgCurve);
      svgCurve.setAttribute("viewBox", `0 0 ${W} ${H}`);
      for (let g = 0; g <= 5; g++) {
        const y = yOf(g * 0.1);
        el("line", { x1: pad.l, y1: y, x2: pad.l + pw, y2: y, stroke: "#e6ebf1" }, svgCurve);
        svgText(svgCurve, pad.l - 6, y + 3, (g * 0.1).toFixed(1), { "text-anchor": "end", "font-size": 9.3, fill: "#4b5c6e" });
        svgText(svgCurve, xOf(g * 0.1), pad.t + ph + 15, (g * 0.1).toFixed(1), { "text-anchor": "middle", "font-size": 9.3, fill: "#4b5c6e" });
      }
      const astar = o1 ? o1.Astar_over_n : 0.2;
      el("rect", { x: xOf(0), y: pad.t, width: xOf(astar) - xOf(0), height: ph, fill: "#fbecee", opacity: 0.5 }, svgCurve);
      el("path", { d: c0.map((p, i) => `${i === 0 ? "M" : "L"} ${xOf(p[0]).toFixed(1)} ${yOf(Math.min(0.5, p[1])).toFixed(1)}`).join(" "), fill: "none", stroke: "#185ba8", "stroke-width": 2.3 }, svgCurve);
      el("path", { d: c1.map((p, i) => `${i === 0 ? "M" : "L"} ${xOf(p[0]).toFixed(1)} ${yOf(Math.min(0.5, p[1])).toFixed(1)}`).join(" "), fill: "none", stroke: "#b33b44", "stroke-width": 2.3 }, svgCurve);
      el("line", { x1: xOf(frac), y1: pad.t, x2: xOf(frac), y2: pad.t + ph, stroke: "#334155", "stroke-dasharray": "4 3", "stroke-width": 1.2 }, svgCurve);
      el("circle", { cx: xOf(frac), cy: yOf(Math.min(0.5, i0)), r: 4.5, fill: "#185ba8", stroke: "#fff", "stroke-width": 1.2 }, svgCurve);
      el("circle", { cx: xOf(frac), cy: yOf(Math.min(0.5, i1)), r: 4.5, fill: "#b33b44", stroke: "#fff", "stroke-width": 1.2 }, svgCurve);

      // Legend & A* label placed safely away from vertical dashed line
      const legX = pad.l + 10;
      el("rect", { x: legX, y: pad.t + 6, width: 112, height: 34, rx: 4, fill: "rgba(255,255,255,0.92)", stroke: "#d8dee6" }, svgCurve);
      el("line", { x1: legX + 8, y1: pad.t + 17, x2: legX + 24, y2: pad.t + 17, stroke: "#185ba8", "stroke-width": 2.2 }, svgCurve);
      svgText(svgCurve, legX + 29, pad.t + 20, "β = 0 (ring)", { "font-size": 8.9, fill: "#16202c" });
      el("line", { x1: legX + 8, y1: pad.t + 31, x2: legX + 24, y2: pad.t + 31, stroke: "#b33b44", "stroke-width": 2.2 }, svgCurve);
      svgText(svgCurve, legX + 29, pad.t + 34, "β = 1 (rewired)", { "font-size": 8.9, fill: "#16202c" });
      svgPillLabel(svgCurve, xOf(astar / 2), pad.t + ph - 12, `A* ≈ ${astar.toFixed(2)} n`, { fill: "#b33b44", bg: "rgba(255,255,255,0.92)", border: "#ebbcc0", "font-size": 8.2 });

      el("rect", { x: pad.l, y: pad.t, width: pw, height: ph, fill: "none", stroke: "#475569", "stroke-width": 1 }, svgCurve);
      svgText(svgCurve, pad.l + pw / 2, H - 6, "Arc fraction |A| / n  (n = 256, T = 64, p ≈ p_c/2)", { "text-anchor": "middle", "font-size": 9.8, fill: "#16202c" });
      const yl = svgText(svgCurve, 13, pad.t + ph / 2, "I(A:R) / (2k)", { "text-anchor": "middle", "font-size": 10, fill: "#16202c" });
      yl.setAttribute("transform", `rotate(-90 13 ${pad.t + ph / 2})`);

      // Domain-wall cartoon: blue domain always connected to reference R
      clear(svgWall);
      svgWall.setAttribute("viewBox", "0 0 408 142");
      const isProtected = frac <= astar;
      const axW = 356 * frac;
      const bx0 = 26;
      const by0 = 22;
      const bh = 86;
      const bw = 356;

      // Circuit interior
      el("rect", { x: bx0, y: by0, width: bw, height: bh, rx: 4, fill: "#f1f5f9", stroke: "#64748b", "stroke-width": 1.2 }, svgWall);
      if (isProtected) {
        // Blue domain stays below the depinned bulk wall, separated from A
        const wy = by0 + 38;
        el("path", { d: `M ${bx0} ${wy} C ${bx0 + 95} ${wy - 14}, ${bx0 + 250} ${wy + 14}, ${bx0 + bw} ${wy} L ${bx0 + bw} ${by0 + bh} L ${bx0} ${by0 + bh} Z`, fill: "#cfe2f7", opacity: 0.9 }, svgWall);
        el("path", { d: `M ${bx0} ${wy} C ${bx0 + 95} ${wy - 14}, ${bx0 + 250} ${wy + 14}, ${bx0 + bw} ${wy}`, fill: "none", stroke: "#0f766e", "stroke-width": 2.4, "stroke-dasharray": "6 3" }, svgWall);
        svgPillLabel(svgWall, 204, 43, "Depinned bulk wall: 2σA* ∼ (σ − σ̃)n", { fill: "#0f766e", bg: "rgba(255,255,255,0.92)", "font-size": 9.1 });
        svgText(svgWall, 204, 88, "Blue R-domain does NOT touch A → I(A:R) = 0", { "text-anchor": "middle", "font-size": 9.2, fill: "#185ba8", "font-weight": 600 });
      } else {
        // Blue domain rises directly up to touch A (pinned wall!)
        const ex = bx0 + axW;
        el("path", { d: `M ${bx0} ${by0} L ${ex} ${by0} Q ${Math.min(bx0 + bw, ex + 26)} ${by0 + 48} ${Math.min(bx0 + bw, ex + 10)} ${by0 + bh} L ${bx0} ${by0 + bh} Z`, fill: "#cfe2f7", opacity: 0.92 }, svgWall);
        el("path", { d: `M ${ex} ${by0} Q ${Math.min(bx0 + bw, ex + 26)} ${by0 + 48} ${Math.min(bx0 + bw, ex + 10)} ${by0 + bh}`, fill: "none", stroke: "#b33b44", "stroke-width": 2.6 }, svgWall);
        svgPillLabel(svgWall, 204, 62, "Pinned wall: blue R-domain touches A → I(A:R) > 0", { fill: "#b33b44", bg: "rgba(255,255,255,0.92)", "font-size": 9.0 });
      }
      // Top region bars A (teal protected / red exposed) and Ā (blue)
      el("rect", { x: bx0, y: 12, width: axW, height: 9, rx: 2, fill: isProtected ? "#0f766e" : "#b33b44" }, svgWall);
      el("rect", { x: bx0 + axW, y: 12, width: bw - axW, height: 9, rx: 2, fill: "#64748b" }, svgWall);
      // Bottom reference R
      el("rect", { x: bx0, y: by0 + bh + 1, width: bw, height: 9, rx: 2, fill: "#185ba8" }, svgWall);
      svgText(svgWall, Math.max(42, bx0 + axW / 2), 9.5, "A", { "text-anchor": "middle", "font-size": 9.3, "font-weight": 700, fill: isProtected ? "#0f766e" : "#b33b44" });
      svgText(svgWall, Math.min(362, bx0 + axW + (bw - axW) / 2), 9.5, "Ā (= Aᶜ)", { "text-anchor": "middle", "font-size": 9.1, fill: "#4b5c6e" });
      svgText(svgWall, 204, 134, "Reference R (bottom, blue) · β = 1 domain-wall picture", { "text-anchor": "middle", "font-size": 9.3, fill: "#4b5c6e" });

      statsEl.innerHTML = [
        `<span class="stat-chip">ring I(A:R)/(2k): <strong style="color:#185ba8">${i0.toFixed(4)}</strong></span>`,
        `<span class="stat-chip">β = 1 I(A:R)/(2k): <strong style="color:#b33b44">${i1.toFixed(4)}</strong></span>`,
        `<span class="stat-chip">mean A*/n (ring / β = 1): <strong>${o0 ? o0.Astar_over_n.toFixed(3) : "—"} / ${o1 ? o1.Astar_over_n.toFixed(3) : "—"}</strong></span>`,
      ].join("");
    }

    function renderRD(showInset) {
      if (!svgRD || !labs.fig2a_main) return;
      const W = 408;
      const H = 212;
      const pad = { l: 48, r: 16, t: 18, b: 38 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;
      const xOf = (r) => pad.l + (r / 1.0) * pw;
      const yOf = (d) => pad.t + ph - (d / 0.16) * ph;

      clear(svgRD);
      svgRD.setAttribute("viewBox", `0 0 ${W} ${H}`);
      for (const rv of [0, 0.2, 0.4, 0.6, 0.8, 1.0]) {
        el("line", { x1: xOf(rv), y1: pad.t, x2: xOf(rv), y2: pad.t + ph, stroke: "#e6ebf1" }, svgRD);
        svgText(svgRD, xOf(rv), pad.t + ph + 15, rv.toFixed(1), { "text-anchor": "middle", "font-size": 9, fill: "#4b5c6e" });
      }
      for (const dv of [0, 0.04, 0.08, 0.12, 0.16]) {
        el("line", { x1: pad.l, y1: yOf(dv), x2: pad.l + pw, y2: yOf(dv), stroke: "#e6ebf1" }, svgRD);
        svgText(svgRD, pad.l - 6, yOf(dv) + 3, dv.toFixed(2), { "text-anchor": "end", "font-size": 8.8, fill: "#4b5c6e" });
      }
      if (!showInset) {
        const order = ["0", "10", "13", "18", "23", "30", "49"];
        for (const j of order) {
          const pts = labs.fig2a_main[j] || [];
          if (!pts.length) continue;
          const col = angleColors[j] || "#666";
          el("path", { d: pts.map((p, i) => `${i === 0 ? "M" : "L"} ${xOf(p[1]).toFixed(1)} ${yOf(p[2]).toFixed(1)}`).join(" "), fill: "none", stroke: col, "stroke-width": 1.9 }, svgRD);
          const hp = pts.find((p) => p[4] === 1);
          if (hp) el("circle", { cx: xOf(hp[1]), cy: yOf(hp[2]), r: 3.6, fill: col, stroke: "#16202c", "stroke-width": 1.1 }, svgRD);
        }
        svgPillLabel(svgRD, xOf(0.77), yOf(0.145), "Circles: p ≈ p_c/2", { fill: "#16202c", bg: "rgba(255,255,255,0.92)", border: "#cbd5e1", "font-size": 8.3 });
        svgPillLabel(svgRD, xOf(0.22), yOf(0.142), "β = 1 (top)", { fill: "#b33b44", bg: "rgba(255,255,255,0.92)", "font-size": 8.5 });
        svgPillLabel(svgRD, xOf(0.68), yOf(0.015), "β = 0 (ring)", { fill: "#185ba8", bg: "rgba(255,255,255,0.92)", "font-size": 8.5 });
      } else {
        const sizes = [96, 128, 160, 192, 224, 256];
        for (const j of ["0", "49"]) {
          sizes.forEach((n, idx) => {
            const pts = labs.fig2a_inset[`j${j}_n${n}`] || [];
            if (!pts.length) return;
            const col = j === "0" ? "#185ba8" : "#b33b44";
            const op = 0.3 + (idx / (sizes.length - 1)) * 0.7;
            el("path", { d: pts.map((p, i) => `${i === 0 ? "M" : "L"} ${xOf(p[0]).toFixed(1)} ${yOf(p[1]).toFixed(1)}`).join(" "), fill: "none", stroke: col, "stroke-width": 1.8, opacity: op.toFixed(2) }, svgRD);
          });
        }
        svgPillLabel(svgRD, xOf(0.68), yOf(0.14), "β = 1 collapses across n", { fill: "#b33b44", bg: "rgba(255,255,255,0.93)", border: "#ebbcc0", "font-size": 8.3 });
        svgPillLabel(svgRD, xOf(0.28), yOf(0.013), "β = 0 drops as n grows", { fill: "#185ba8", bg: "rgba(255,255,255,0.93)", border: "#bfd7f4", "font-size": 8.3 });
      }
      el("rect", { x: pad.l, y: pad.t, width: pw, height: ph, fill: "none", stroke: "#475569", "stroke-width": 1 }, svgRD);
      svgText(svgRD, pad.l + pw / 2, H - 6, "Code rate ⟨k | k > 0⟩ / n  (T = 8 log₂ n)", { "text-anchor": "middle", "font-size": 9.6, fill: "#16202c" });
      const yl = svgText(svgRD, 13, pad.t + ph / 2, "⟨d_cont | k > 0⟩ / n", { "text-anchor": "middle", "font-size": 9.5, fill: "#16202c" });
      yl.setAttribute("transform", `rotate(-90 13 ${pad.t + ph / 2})`);
    }

    function renderD() {
      if (!svgD || !labs.fig2c_D) return;
      const W = 408;
      const H = 212;
      const pad = { l: 48, r: 16, t: 18, b: 38 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;
      const xMin = Math.log10(55);
      const xMax = Math.log10(38000);
      const yMin = -4.9;
      const yMax = 2.6;
      const xOf = (n) => pad.l + ((Math.log10(n) - xMin) / (xMax - xMin)) * pw;
      const yOf = (d) => pad.t + ph - ((d - yMin) / (yMax - yMin)) * ph;

      clear(svgD);
      svgD.setAttribute("viewBox", `0 0 ${W} ${H}`);
      for (const n of [64, 256, 1024, 4096, 16384, 32768]) {
        el("line", { x1: xOf(n), y1: pad.t, x2: xOf(n), y2: pad.t + ph, stroke: "#e6ebf1" }, svgD);
        svgText(svgD, xOf(n), pad.t + ph + 15, n >= 1024 ? `${n / 1024}k` : String(n), { "text-anchor": "middle", "font-size": 8.9, fill: "#4b5c6e" });
      }
      for (const dv of [-4, -2, 0, 2]) {
        el("line", { x1: pad.l, y1: yOf(dv), x2: pad.l + pw, y2: yOf(dv), stroke: dv === 0 ? "#64748b" : "#e6ebf1", "stroke-dasharray": dv === 0 ? "4 3" : "" }, svgD);
        svgText(svgD, pad.l - 6, yOf(dv) + 3, String(dv), { "text-anchor": "end", "font-size": 9, fill: "#4b5c6e" });
      }
      for (const j of ["0", "10", "13", "18", "23", "30", "49"]) {
        const pts = labs.fig2c_D[j] || [];
        if (!pts.length) continue;
        el("path", { d: pts.map((p, i) => `${i === 0 ? "M" : "L"} ${xOf(p[0]).toFixed(1)} ${yOf(p[1]).toFixed(1)}`).join(" "), fill: "none", stroke: angleColors[j], "stroke-width": 1.9 }, svgD);
      }
      svgPillLabel(svgD, xOf(6500), yOf(1.1), "β = 1 stays finite", { fill: "#b33b44", bg: "rgba(255,255,255,0.93)", border: "#ebbcc0", "font-size": 8.3 });
      svgPillLabel(svgD, xOf(2600), yOf(-3.4), "ring → 0⁻ as n → ∞", { fill: "#185ba8", bg: "rgba(255,255,255,0.93)", border: "#bfd7f4", "font-size": 8.3 });
      el("rect", { x: pad.l, y: pad.t, width: pw, height: ph, fill: "none", stroke: "#475569", "stroke-width": 1 }, svgD);
      svgText(svgD, pad.l + pw / 2, H - 6, "System size n (qubits, log scale)", { "text-anchor": "middle", "font-size": 9.6, fill: "#16202c" });
      const yl = svgText(svgD, 13, pad.t + ph / 2, "100 × 𝒟(β, 0.1, n)", { "text-anchor": "middle", "font-size": 9.5, fill: "#16202c" });
      yl.setAttribute("transform", `rotate(-90 13 ${pad.t + ph / 2})`);
    }

    slider.addEventListener("input", () => renderArc(parseFloat(slider.value)));
    if (btnMain && btnInset) {
      btnMain.addEventListener("click", () => {
        btnMain.classList.add("active");
        btnInset.classList.remove("active");
        renderRD(false);
      });
      btnInset.addEventListener("click", () => {
        btnInset.classList.add("active");
        btnMain.classList.remove("active");
        renderRD(true);
      });
    }
    renderArc(0.15);
    renderRD(false);
    renderD();
  }

  // ---- Lab 4: IID Erasure + Postselection Retention Bars (Real Fig. 2(d) data) ----
  function initLab4(labs) {
    const svg = document.getElementById("lab4-svg");
    const svgBars = document.getElementById("lab4-bars-svg");
    const slider = document.getElementById("lab4-e");
    const valEl = document.getElementById("lab4-e-val");
    const statsEl = document.getElementById("lab4-stats");
    if (!svg || !slider || !labs.fig2d) return;

    const series = [
      { key: "b0_all", label: "ring, all", color: "#185ba8", dash: "", filled: true },
      { key: "b0_d2", label: "ring, d ≥ 2", color: "#185ba8", dash: "4 3", filled: false },
      { key: "b1_all", label: "β = 1, all", color: "#b33b44", dash: "", filled: true },
      { key: "b1_d2", label: "β = 1, d ≥ 2", color: "#b33b44", dash: "4 3", filled: false },
    ];
    const eMin = -4;
    const eMax = -0.6;
    const pMin = -8;
    const pMax = 0;

    const nearestPoint = (pts, targetE) => pts.reduce((best, p) => (Math.abs(Math.log10(p[0]) - Math.log10(targetE)) < Math.abs(Math.log10(best[0]) - Math.log10(targetE)) ? p : best), pts[0]);

    function render(logE) {
      const eTarget = Math.pow(10, logE);
      const W = 438;
      const H = 266;
      const pad = { l: 54, r: 18, t: 18, b: 40 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;
      const xOf = (e) => pad.l + ((Math.log10(e) - eMin) / (eMax - eMin)) * pw;
      const yOf = (p) => pad.t + ph - ((Math.log10(Math.max(1e-8, p)) - pMin) / (pMax - pMin)) * ph;

      clear(svg);
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      for (let ex = -4; ex <= -1; ex++) {
        const x = xOf(Math.pow(10, ex));
        el("line", { x1: x, y1: pad.t, x2: x, y2: pad.t + ph, stroke: "#e6ebf1" }, svg);
        svgText(svg, x, pad.t + ph + 15, `10${supNum(ex)}`, { "text-anchor": "middle", "font-size": 9.5, fill: "#4b5c6e" });
      }
      for (let py = -8; py <= 0; py += 2) {
        const y = yOf(Math.pow(10, py));
        el("line", { x1: pad.l, y1: y, x2: pad.l + pw, y2: y, stroke: "#e6ebf1" }, svg);
        svgText(svg, pad.l - 7, y + 3, py === 0 ? "1" : `10${supNum(py)}`, { "text-anchor": "end", "font-size": 9.5, fill: "#4b5c6e" });
      }

      // Slope guides e and e² placed clearly
      el("line", { x1: xOf(2.5e-4), y1: yOf(1.2e-3), x2: xOf(2.5e-3), y2: yOf(1.2e-2), stroke: "#94a3b8", "stroke-width": 1.3, "stroke-dasharray": "3 3" }, svg);
      svgPillLabel(svg, xOf(8e-4), yOf(1.4e-2), "∼ e", { fill: "#475569", bg: "rgba(255,255,255,0.9)", "font-size": 8.9 });
      el("line", { x1: xOf(5e-4), y1: yOf(2.5e-7), x2: xOf(5e-3), y2: yOf(2.5e-5), stroke: "#94a3b8", "stroke-width": 1.3, "stroke-dasharray": "3 3" }, svg);
      svgPillLabel(svg, xOf(2.2e-3), yOf(1.8e-6), "∼ e²", { fill: "#475569", bg: "rgba(255,255,255,0.9)", "font-size": 8.9 });

      const hits = {};
      for (const s of series) {
        const pts = (labs.fig2d.points[s.key] || []).filter((p) => p[1] >= 1e-8 && p[0] >= 1e-4 && p[0] <= 0.28);
        if (!pts.length) continue;
        el("path", { d: pts.map((p, i) => `${i === 0 ? "M" : "L"} ${xOf(p[0]).toFixed(1)} ${yOf(p[1]).toFixed(1)}`).join(" "), fill: "none", stroke: s.color, "stroke-width": 2, "stroke-dasharray": s.dash }, svg);
        for (const p of pts) {
          el("circle", { cx: xOf(p[0]), cy: yOf(p[1]), r: 2.7, fill: s.filled ? s.color : "#ffffff", stroke: s.color, "stroke-width": 1.2 }, svg);
        }
        hits[s.key] = nearestPoint(pts, eTarget);
      }

      const xLine = xOf(hits.b1_all ? hits.b1_all[0] : eTarget);
      el("line", { x1: xLine, y1: pad.t, x2: xLine, y2: pad.t + ph, stroke: "#334155", "stroke-dasharray": "4 3", "stroke-width": 1.2 }, svg);
      for (const s of series) {
        if (hits[s.key]) {
          el("circle", { cx: xOf(hits[s.key][0]), cy: yOf(hits[s.key][1]), r: 4.8, fill: s.filled ? s.color : "#fff", stroke: s.color, "stroke-width": 2 }, svg);
        }
      }

      // Legend moved to completely clear bottom-right box
      const lx = pad.l + pw - 110;
      const ly0 = pad.t + ph - 66;
      el("rect", { x: lx, y: ly0, width: 102, height: 60, rx: 4, fill: "rgba(255,255,255,0.95)", stroke: "#d8dee6" }, svg);
      series.forEach((s, idx) => {
        const y = ly0 + 14 + idx * 13.5;
        el("line", { x1: lx + 8, y1: y - 3, x2: lx + 23, y2: y - 3, stroke: s.color, "stroke-width": 2, "stroke-dasharray": s.dash }, svg);
        svgText(svg, lx + 28, y, s.label, { "font-size": 8.9, fill: "#16202c" });
      });

      el("rect", { x: pad.l, y: pad.t, width: pw, height: ph, fill: "none", stroke: "#475569", "stroke-width": 1 }, svg);
      svgText(svg, pad.l + pw / 2, H - 6, "Independent erasure probability e (log scale)", { "text-anchor": "middle", "font-size": 9.8, fill: "#16202c" });
      const yl = svgText(svg, 13, pad.t + ph / 2, "⟨P_f(e)⟩ (log scale)", { "text-anchor": "middle", "font-size": 9.8, fill: "#16202c" });
      yl.setAttribute("transform", `rotate(-90 13 ${pad.t + ph / 2})`);

      const b1a = hits.b1_all ? hits.b1_all[1] : NaN;
      const b1d = hits.b1_d2 ? hits.b1_d2[1] : NaN;
      const ratio = b1d > 0 ? b1a / b1d : NaN;
      const eShown = hits.b1_all ? hits.b1_all[0] : eTarget;
      valEl.textContent = `e ≈ ${fmtSci(eShown)}`;
      statsEl.innerHTML = [
        `<span class="stat-chip">ring (all / d ≥ 2): <strong>${hits.b0_all ? fmtSci(hits.b0_all[1]) : "—"} / ${hits.b0_d2 ? fmtSci(hits.b0_d2[1]) : "—"}</strong></span>`,
        `<span class="stat-chip">β = 1 (all / d ≥ 2): <strong>${fmtSci(b1a)} / ${fmtSci(b1d)}</strong></span>`,
        `<span class="stat-chip">β = 1 reduction: <strong style="color:#0f766e">${Number.isFinite(ratio) ? ratio.toFixed(0) + "×" : "—"}</strong></span>`,
      ].join("");
    }

    function renderBars() {
      if (!svgBars || !labs.fig2d.shares) return;
      const W = 438;
      const H = 104;
      clear(svgBars);
      svgBars.setAttribute("viewBox", `0 0 ${W} ${H}`);
      svgText(svgBars, 12, 16, "Share surviving d ≥ 2 (1,000 surviving codes; q+ = 1)", { "font-size": 9.6, "font-weight": 700, fill: "#334155" });
      const rows = labs.fig2d.shares.slice().sort((a, b) => a.beta - b.beta);
      rows.forEach((r, i) => {
        const y = 30 + i * 32;
        const pct = r.share * 100;
        const barW = 240 * r.share;
        const col = r.beta === 0 ? "#185ba8" : "#b33b44";
        svgText(svgBars, 82, y + 14, r.beta === 0 ? "Ring (β = 0)" : "Rewired (β = 1)", { "text-anchor": "end", "font-size": 9.5, "font-weight": 600, fill: col });
        el("rect", { x: 92, y, width: 240, height: 20, rx: 4, fill: "#e6ebf1" }, svgBars);
        el("rect", { x: 92, y, width: Math.max(2, barW), height: 20, rx: 4, fill: col }, svgBars);
        svgText(svgBars, 340, y + 14, `${pct.toFixed(1)}% (${r.codes_d2}/${r.codes})`, { "font-size": 9.3, "font-weight": 700, fill: "#16202c" });
      });
    }

    slider.addEventListener("input", () => render(parseFloat(slider.value)));
    render(-2.0);
    renderBars();
  }

  // ---- Lab 5: Encoding Fronts, Scaling Fits, Fig. 3(c) T_enc vs T_{1/n}, Fig. S7(b) ----
  function initLab5(labs) {
    const svgFront = document.getElementById("lab5-front-svg");
    const svgScale = document.getElementById("lab5-scale-svg");
    const svg3c = document.getElementById("lab5-3c-svg");
    const svgS7 = document.getElementById("lab5-s7-svg");
    const btnRaw = document.getElementById("lab5-raw");
    const btnCol = document.getElementById("lab5-collapse");
    if (!svgFront || !svgScale) return;

    function drawFront(collapsed) {
      const W = 408;
      const H = 228;
      const pad = { l: 46, r: 16, t: 18, b: 38 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;
      clear(svgFront);
      svgFront.setAttribute("viewBox", `0 0 ${W} ${H}`);

      const sizes = [256, 512, 1024, 2048, 4096];
      const yOf = (phi) => pad.t + ph - phi * ph;
      const xOf = collapsed
        ? (u) => pad.l + ((u + 3.5) / 8.5) * pw
        : (t) => pad.l + ((Math.log10(Math.max(10, t)) - Math.log10(15)) / (Math.log10(600) - Math.log10(15))) * pw;

      for (let g = 0; g <= 4; g++) {
        const y = yOf(g * 0.25);
        el("line", { x1: pad.l, y1: y, x2: pad.l + pw, y2: y, stroke: g === 2 ? "#64748b" : "#e6ebf1", "stroke-dasharray": g === 2 ? "4 3" : "" }, svgFront);
        svgText(svgFront, pad.l - 6, y + 3, (g * 0.25).toFixed(2), { "text-anchor": "end", "font-size": 9.2, fill: "#4b5c6e" });
      }
      const ticks = collapsed ? [-3, -1.5, 0, 1.5, 3, 4.5] : [20, 40, 80, 160, 320, 512];
      for (const v of ticks) svgText(svgFront, xOf(v), pad.t + ph + 15, String(v), { "text-anchor": "middle", "font-size": 9.2, fill: "#4b5c6e" });

      const src = collapsed ? labs.fig3b : labs.fig3a;
      for (const beta of [0, 1]) {
        sizes.forEach((n, idx) => {
          const pts = src[`b${beta}_n${n}`];
          if (!pts || !pts.length) return;
          const alpha = 0.32 + (idx / (sizes.length - 1)) * 0.68;
          const color = beta === 0 ? "#185ba8" : "#b33b44";
          const dStr = pts
            .filter((p) => (collapsed ? p[0] >= -3.5 && p[0] <= 5 : p[0] >= 15 && p[0] <= 600))
            .map((p, i) => `${i === 0 ? "M" : "L"} ${xOf(p[0]).toFixed(1)} ${yOf(p[1]).toFixed(1)}`)
            .join(" ");
          if (dStr) el("path", { d: dStr, fill: "none", stroke: color, "stroke-width": 1.9, opacity: alpha.toFixed(2) }, svgFront);
        });
      }

      svgPillLabel(svgFront, pad.l + 6, yOf(0.5) - 6, "Φₙ = 1/2 (T_enc)", { anchor: "start", fill: "#334155", bg: "rgba(255,255,255,0.92)", "font-size": 8.2 });
      const lx = pad.l + pw - 140;
      const ly = pad.t + ph - 50;
      el("rect", { x: lx, y: ly, width: 132, height: 44, rx: 4, fill: "rgba(255,255,255,0.94)", stroke: "#d8dee6" }, svgFront);
      el("line", { x1: lx + 8, y1: ly + 13, x2: lx + 23, y2: ly + 13, stroke: "#b33b44", "stroke-width": 2 }, svgFront);
      svgText(svgFront, lx + 28, ly + 16, "β = 1 (rewired)", { "font-size": 8.6, fill: "#16202c" });
      el("line", { x1: lx + 8, y1: ly + 26, x2: lx + 23, y2: ly + 26, stroke: "#185ba8", "stroke-width": 2 }, svgFront);
      svgText(svgFront, lx + 28, ly + 29, "β = 0 (ring)", { "font-size": 8.6, fill: "#16202c" });
      svgText(svgFront, lx + 8, ly + 39, "n = 256…4,096 (lighter = smaller)", { "font-size": 7.4, fill: "#64748b" });

      el("rect", { x: pad.l, y: pad.t, width: pw, height: ph, fill: "none", stroke: "#475569", "stroke-width": 1 }, svgFront);
      svgText(svgFront, pad.l + pw / 2, H - 6, collapsed ? "Rescaled depth u = (T − T_enc) / w" : "Circuit depth T (layers, log scale)", { "text-anchor": "middle", "font-size": 9.8, fill: "#16202c" });
      const yl = svgText(svgFront, 13, pad.t + ph / 2, "Φₙ(T)", { "text-anchor": "middle", "font-size": 10, fill: "#16202c" });
      yl.setAttribute("transform", `rotate(-90 13 ${pad.t + ph / 2})`);
    }

    function drawScale() {
      const W = 408;
      const H = 228;
      const pad = { l: 48, r: 16, t: 18, b: 38 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;
      clear(svgScale);
      svgScale.setAttribute("viewBox", `0 0 ${W} ${H}`);

      const xMin = Math.log10(55);
      const xMax = Math.log10(40000);
      const yMin = Math.log10(18);
      const yMax = Math.log10(1000);
      const xOf = (n) => pad.l + ((Math.log10(n) - xMin) / (xMax - xMin)) * pw;
      const yOf = (t) => pad.t + ph - ((Math.log10(t) - yMin) / (yMax - yMin)) * ph;

      for (const n of [64, 256, 1024, 4096, 16384, 32768]) {
        el("line", { x1: xOf(n), y1: pad.t, x2: xOf(n), y2: pad.t + ph, stroke: "#e6ebf1" }, svgScale);
        svgText(svgScale, xOf(n), pad.t + ph + 15, n >= 1024 ? `${n / 1024}k` : String(n), { "text-anchor": "middle", "font-size": 9, fill: "#4b5c6e" });
      }
      for (const t of [25, 50, 100, 200, 400, 800]) {
        el("line", { x1: pad.l, y1: yOf(t), x2: pad.l + pw, y2: yOf(t), stroke: "#e6ebf1" }, svgScale);
        svgText(svgScale, pad.l - 6, yOf(t) + 3, String(t), { "text-anchor": "end", "font-size": 9.1, fill: "#4b5c6e" });
      }

      // Overlay actual fits from fig3d_fits
      (labs.fig3d_fits || []).forEach((fit) => {
        const isRing = String(fit.beta) === "0";
        const col = isRing ? "#185ba8" : "#b33b44";
        const xs = [];
        for (let i = 0; i <= 40; i++) {
          const n = 512 * Math.pow(32768 / 512, i / 40);
          const tv = fit.law === "power" ? Math.exp(fit.intercept) * Math.pow(n, fit.slope) : fit.intercept + fit.slope * Math.log(n);
          xs.push(`${i === 0 ? "M" : "L"} ${xOf(n).toFixed(1)} ${yOf(tv).toFixed(1)}`);
        }
        el("path", { d: xs.join(" "), fill: "none", stroke: col, "stroke-width": 1.6, "stroke-dasharray": "4 3", opacity: 0.9 }, svgScale);
      });

      for (const beta of [0, 1]) {
        const pts = labs.fig3d_tc.filter((r) => r[0] === beta).sort((a, b) => a[1] - b[1]);
        const col = beta === 0 ? "#185ba8" : "#b33b44";
        for (const r of pts) el("circle", { cx: xOf(r[1]), cy: yOf(r[2]), r: 3.1, fill: col }, svgScale);
      }

      svgPillLabel(svgScale, xOf(210), yOf(480), "ring: ∼ n⁰·⁴⁰² (702 at 32k)", { anchor: "start", fill: "#185ba8", bg: "rgba(255,255,255,0.94)", border: "#bfd7f4", "font-size": 8.6 });
      svgPillLabel(svgScale, xOf(3400), yOf(24), "β = 1: a + 5.01 ln n (62 at 32k)", { anchor: "middle", fill: "#b33b44", bg: "rgba(255,255,255,0.94)", border: "#ebbcc0", "font-size": 8.6 });

      el("rect", { x: pad.l, y: pad.t, width: pw, height: ph, fill: "none", stroke: "#475569", "stroke-width": 1 }, svgScale);
      svgText(svgScale, pad.l + pw / 2, H - 6, "System size n (qubits, log scale)", { "text-anchor": "middle", "font-size": 9.8, fill: "#16202c" });
      const yl = svgText(svgScale, 13, pad.t + ph / 2, "T_enc (layers, log scale)", { "text-anchor": "middle", "font-size": 9.8, fill: "#16202c" });
      yl.setAttribute("transform", `rotate(-90 13 ${pad.t + ph / 2})`);
    }

    function drawFig3c() {
      if (!svg3c || !labs.fig3c_map || !labs.fig3c_fronts) return;
      const W = 408;
      const H = 204;
      const pad = { l: 48, r: 16, t: 18, b: 36 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;
      const pMin = Math.log10(0.05);
      const pMax = Math.log10(0.45);
      const tMin = Math.log10(1);
      const tMax = Math.log10(1000);
      const xOf = (p) => pad.l + ((Math.log10(p) - pMin) / (pMax - pMin)) * pw;
      const yOf = (t) => pad.t + ph - ((Math.log10(t) - tMin) / (tMax - tMin)) * ph;

      clear(svg3c);
      svg3c.setAttribute("viewBox", `0 0 ${W} ${H}`);
      el("rect", { x: pad.l, y: pad.t, width: pw, height: ph, fill: "#d2d2d2" }, svg3c);

      const rates = labs.fig3c_map.rates.filter((r) => r >= 0.05 && r <= 0.45);
      const depths = labs.fig3c_map.depths;
      const rLog = rates.map((r) => Math.log10(r));
      const tLog = depths.map((t) => Math.log10(t));
      const edgeOf = (arr, i, minB, maxB) => [i === 0 ? minB : (arr[i - 1] + arr[i]) / 2, i === arr.length - 1 ? maxB : (arr[i] + arr[i + 1]) / 2];
      const rIdx = new Map(rates.map((r, i) => [r, i]));
      const tIdx = new Map(depths.map((t, i) => [t, i]));

      for (const [p, t, ell] of labs.fig3c_map.cells) {
        if (!rIdx.has(p) || ell === null) continue;
        const [plo, phi] = edgeOf(rLog, rIdx.get(p), pMin, pMax);
        const [tlo, thi] = edgeOf(tLog, tIdx.get(t), tMin, tMax);
        const u = Math.max(0, Math.min(1, (Math.log10(Math.max(1e-4, ell)) + 4) / 4));
        const fill = ell < 1 / 2048 ? "#bfdbfe" : `rgb(${Math.round(250 - 200 * (1 - u))},${Math.round(230 - 140 * u)},${Math.round(120 + 60 * (1 - u))})`;
        el("rect", {
          x: (pad.l + ((plo - pMin) / (pMax - pMin)) * pw).toFixed(1),
          y: (pad.t + ph - ((thi - tMin) / (tMax - tMin)) * ph).toFixed(1),
          width: (((phi - plo) / (pMax - pMin)) * pw + 0.6).toFixed(1),
          height: (((thi - tlo) / (tMax - tMin)) * ph + 0.6).toFixed(1),
          fill,
        }, svg3c);
      }

      const drawCurve = (name, col) => {
        const pts = (labs.fig3c_fronts[name] || []).filter((q) => q[0] >= 0.05 && q[0] <= 0.45 && q[1] >= 1 && q[1] <= 1000);
        if (pts.length) el("path", { d: pts.map((q, i) => `${i === 0 ? "M" : "L"} ${xOf(q[0]).toFixed(1)} ${yOf(q[1]).toFixed(1)}`).join(" "), fill: "none", stroke: col, "stroke-width": 2.3 }, svg3c);
      };
      drawCurve("T_enc", "#185ba8");
      drawCurve("T_1n", "#16202c");
      svgPillLabel(svg3c, xOf(0.11), yOf(24), "T_enc (median)", { fill: "#185ba8", bg: "rgba(255,255,255,0.92)", "font-size": 8.4 });
      svgPillLabel(svg3c, xOf(0.105), yOf(380), "T_1/n (⟨ℓ⟩ < 1)", { fill: "#16202c", bg: "rgba(255,255,255,0.92)", "font-size": 8.4 });
      el("rect", { x: pad.l, y: pad.t, width: pw, height: ph, fill: "none", stroke: "#475569", "stroke-width": 1 }, svg3c);
      for (const p of [0.05, 0.1, 0.2, 0.4]) svgText(svg3c, xOf(p), pad.t + ph + 14, String(p), { "text-anchor": "middle", "font-size": 8.9, fill: "#4b5c6e" });
      for (const t of [1, 10, 100, 1000]) svgText(svg3c, pad.l - 6, yOf(t) + 3, String(t), { "text-anchor": "end", "font-size": 8.9, fill: "#4b5c6e" });
      svgText(svg3c, pad.l + pw / 2, H - 5, "Measurement rate p  (n = 2,048, β = 1)", { "text-anchor": "middle", "font-size": 9.3, fill: "#16202c" });
      const yl = svgText(svg3c, 13, pad.t + ph / 2, "Depth T (layers)", { "text-anchor": "middle", "font-size": 9.3, fill: "#16202c" });
      yl.setAttribute("transform", `rotate(-90 13 ${pad.t + ph / 2})`);
    }

    function drawFigS7() {
      if (!svgS7 || !labs.figS7b) return;
      const W = 408;
      const H = 204;
      const pad = { l: 48, r: 16, t: 22, b: 36 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;
      const xOf = (th) => pad.l + (th / (Math.PI / 2)) * pw;
      const yOf = (r) => pad.t + ph - ((r + 0.04) / 1.12) * ph;

      clear(svgS7);
      svgS7.setAttribute("viewBox", `0 0 ${W} ${H}`);
      for (const v of [0.0, 0.25, 0.5, 0.75, 1.0]) {
        el("line", { x1: pad.l, y1: yOf(v), x2: pad.l + pw, y2: yOf(v), stroke: "#e6ebf1" }, svgS7);
        svgText(svgS7, pad.l - 6, yOf(v) + 3, v.toFixed(2), { "text-anchor": "end", "font-size": 8.8, fill: "#4b5c6e" });
      }
      for (const b of [0, 0.1, 0.25, 0.5, 1]) svgText(svgS7, xOf(Math.asin(Math.sqrt(b))), 14, String(b), { "text-anchor": "middle", "font-size": 8.2, fill: "#64748b" });
      for (const [lbl, f] of [["0", 0], ["π/8", 0.25], ["π/4", 0.5], ["3π/8", 0.75], ["π/2", 1]]) {
        svgText(svgS7, xOf(f * Math.PI / 2), pad.t + ph + 14, lbl, { "text-anchor": "middle", "font-size": 8.9, fill: "#4b5c6e" });
      }
      const rows = labs.figS7b;
      const top = rows.map((r) => `${xOf(r[1]).toFixed(1)},${yOf(r[5]).toFixed(1)}`).join(" ");
      const bot = rows.slice().reverse().map((r) => `${xOf(r[1]).toFixed(1)},${yOf(r[4]).toFixed(1)}`).join(" ");
      el("polygon", { points: `${top} ${bot}`, fill: "#b33b44", opacity: 0.16 }, svgS7);
      el("path", { d: rows.map((r, i) => `${i === 0 ? "M" : "L"} ${xOf(r[1]).toFixed(1)} ${yOf(r[3]).toFixed(1)}`).join(" "), fill: "none", stroke: "#b33b44", "stroke-width": 2.2 }, svgS7);
      const th10 = Math.asin(Math.sqrt(0.1));
      el("line", { x1: xOf(th10), y1: pad.t, x2: xOf(th10), y2: pad.t + ph, stroke: "#0f766e", "stroke-dasharray": "4 3", "stroke-width": 1.3 }, svgS7);
      svgPillLabel(svgS7, xOf(th10) + 60, yOf(0.56), "β ≈ 0.10: ~77% of drop", { fill: "#0f766e", bg: "rgba(255,255,255,0.92)", border: "#9ed2c8", "font-size": 8.2 });
      el("rect", { x: pad.l, y: pad.t, width: pw, height: ph, fill: "none", stroke: "#475569", "stroke-width": 1 }, svgS7);
      svgText(svgS7, pad.l + pw / 2, H - 5, "Angle θ  (top axis: β = sin²θ)", { "text-anchor": "middle", "font-size": 9.3, fill: "#16202c" });
      const yl = svgText(svgS7, 13, pad.t + ph / 2, "ΔT_enc(β) / ΔT_enc(1)", { "text-anchor": "middle", "font-size": 9.1, fill: "#16202c" });
      yl.setAttribute("transform", `rotate(-90 13 ${pad.t + ph / 2})`);
    }

    if (btnRaw && btnCol) {
      btnRaw.addEventListener("click", () => {
        btnRaw.classList.add("active");
        btnCol.classList.remove("active");
        drawFront(false);
      });
      btnCol.addEventListener("click", () => {
        btnCol.classList.add("active");
        btnRaw.classList.remove("active");
        drawFront(true);
      });
    }
    drawFront(false);
    drawScale();
    drawFig3c();
    drawFigS7();
  }

  // ---- Lab 6: 50-Angle FSS, λ₂ Inset, & Fig. 4(c–d) Scaling Collapse Explorer ----
  function initLab6(labs) {
    const svgPc = document.getElementById("lab6-pc-svg");
    const svgExp = document.getElementById("lab6-exp-svg");
    const svgLam = document.getElementById("lab6-lam-svg");
    const svgCol = document.getElementById("lab6-col-svg");
    const slider = document.getElementById("lab6-j");
    const valEl = document.getElementById("lab6-j-val");
    const statsEl = document.getElementById("lab6-stats");
    const presets = document.querySelectorAll("[data-lab6-j]");
    const btnColX = document.getElementById("lab6-col-x");
    const btnColP = document.getElementById("lab6-col-p");
    const btnB0 = document.getElementById("lab6-col-b0");
    const btnB1 = document.getElementById("lab6-col-b1");
    if (!svgPc || !svgExp || !slider || !labs.fig4a_pc) return;

    const pcs = labs.fig4a_pc;
    const exps = labs.fig4b_exp;
    const thMax = Math.PI / 2;
    let colMode = "x";
    let colBeta = "b1";

    function drawAll(jSel) {
      presets.forEach((b) => b.classList.toggle("active", parseInt(b.getAttribute("data-lab6-j"), 10) === jSel));

      const W = 408;
      const H = 204;
      const pad = { l: 46, r: 14, t: 24, b: 36 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;
      const xOf = (th) => pad.l + (th / thMax) * pw;
      const yPc = (v) => pad.t + ph - ((v - 0.12) / 0.28) * ph;

      clear(svgPc);
      svgPc.setAttribute("viewBox", `0 0 ${W} ${H}`);
      for (const v of [0.15, 0.20, 0.25, 0.30, 0.35, 0.40]) {
        el("line", { x1: pad.l, y1: yPc(v), x2: pad.l + pw, y2: yPc(v), stroke: "#e6ebf1" }, svgPc);
        svgText(svgPc, pad.l - 6, yPc(v) + 3, v.toFixed(2), { "text-anchor": "end", "font-size": 9, fill: "#4b5c6e" });
      }
      svgText(svgPc, pad.l - 8, 14, "β =", { "text-anchor": "end", "font-size": 8.4, "font-weight": 600, fill: "#64748b" });
      for (const b of [0, 0.1, 0.25, 0.5, 0.75, 1]) svgText(svgPc, xOf(Math.asin(Math.sqrt(b))), 14, String(b), { "text-anchor": "middle", "font-size": 8.3, fill: "#64748b" });
      for (const [lbl, f] of [["0", 0], ["π/8", 0.25], ["π/4", 0.5], ["3π/8", 0.75], ["π/2", 1]]) {
        svgText(svgPc, xOf(f * thMax), pad.t + ph + 15, lbl, { "text-anchor": "middle", "font-size": 8.9, fill: "#4b5c6e" });
      }

      const bandTop = pcs.map((r) => `${xOf(r[1]).toFixed(1)},${yPc(r[5]).toFixed(1)}`).join(" ");
      const bandBot = pcs.slice().reverse().map((r) => `${xOf(r[1]).toFixed(1)},${yPc(r[4]).toFixed(1)}`).join(" ");
      el("polygon", { points: `${bandTop} ${bandBot}`, fill: "#cbd5e1", opacity: 0.7 }, svgPc);
      el("path", { d: pcs.map((r, i) => `${i === 0 ? "M" : "L"} ${xOf(r[1]).toFixed(1)} ${yPc(r[3]).toFixed(1)}`).join(" "), fill: "none", stroke: "#16202c", "stroke-width": 2.2 }, svgPc);
      const curPc = pcs[jSel];
      el("line", { x1: xOf(curPc[1]), y1: pad.t, x2: xOf(curPc[1]), y2: pad.t + ph, stroke: "#b33b44", "stroke-dasharray": "3 3", "stroke-width": 1.3 }, svgPc);
      el("circle", { cx: xOf(curPc[1]), cy: yPc(curPc[3]), r: 4.5, fill: "#b33b44", stroke: "#fff", "stroke-width": 1.2 }, svgPc);
      el("rect", { x: pad.l, y: pad.t, width: pw, height: ph, fill: "none", stroke: "#475569", "stroke-width": 1 }, svgPc);
      svgText(svgPc, pad.l + pw / 2, H - 5, "Rewiring angle θ  (top axis: β = sin²θ)", { "text-anchor": "middle", "font-size": 9.5, fill: "#16202c" });
      svgText(svgPc, 12, pad.t + ph / 2, "p_c", { "text-anchor": "middle", "font-size": 10, "font-weight": 700, fill: "#16202c" });

      // Exponents ν & z
      clear(svgExp);
      svgExp.setAttribute("viewBox", `0 0 ${W} ${H}`);
      const pad2 = { l: 46, r: 42, t: 18, b: 36 };
      const pw2 = W - pad2.l - pad2.r;
      const ph2 = H - pad2.t - pad2.b;
      const x2 = (th) => pad2.l + (th / thMax) * pw2;
      const yNu = (v) => pad2.t + ph2 - ((v - 1.0) / 1.6) * ph2;
      const yZ = (v) => pad2.t + ph2 - ((v - 0.1) / 1.0) * ph2;

      for (const nv of [1.0, 1.5, 2.0, 2.5]) {
        el("line", { x1: pad2.l, y1: yNu(nv), x2: pad2.l + pw2, y2: yNu(nv), stroke: "#e6ebf1" }, svgExp);
        svgText(svgExp, pad2.l - 6, yNu(nv) + 3, nv.toFixed(1), { "text-anchor": "end", "font-size": 8.9, fill: "#6d2875" });
      }
      for (const zv of [0.2, 0.5, 0.8, 1.0]) svgText(svgExp, pad2.l + pw2 + 6, yZ(zv) + 3, zv.toFixed(1), { "text-anchor": "start", "font-size": 8.9, fill: "#1e7a46" });
      for (const [lbl, f] of [["0", 0], ["π/8", 0.25], ["π/4", 0.5], ["3π/8", 0.75], ["π/2", 1]]) {
        svgText(svgExp, x2(f * thMax), pad2.t + ph2 + 15, lbl, { "text-anchor": "middle", "font-size": 8.9, fill: "#4b5c6e" });
      }
      const nuTop = exps.map((r) => `${x2(pcs[r[0]][1]).toFixed(1)},${yNu(r[3]).toFixed(1)}`).join(" ");
      const nuBot = exps.slice().reverse().map((r) => `${x2(pcs[r[0]][1]).toFixed(1)},${yNu(r[2]).toFixed(1)}`).join(" ");
      el("polygon", { points: `${nuTop} ${nuBot}`, fill: "#6d2875", opacity: 0.16 }, svgExp);
      const zTop = exps.map((r) => `${x2(pcs[r[0]][1]).toFixed(1)},${yZ(r[6]).toFixed(1)}`).join(" ");
      const zBot = exps.slice().reverse().map((r) => `${x2(pcs[r[0]][1]).toFixed(1)},${yZ(r[5]).toFixed(1)}`).join(" ");
      el("polygon", { points: `${zTop} ${zBot}`, fill: "#1e7a46", opacity: 0.16 }, svgExp);
      el("path", { d: exps.map((r, i) => `${i === 0 ? "M" : "L"} ${x2(pcs[r[0]][1]).toFixed(1)} ${yNu(r[1]).toFixed(1)}`).join(" "), fill: "none", stroke: "#6d2875", "stroke-width": 2.2 }, svgExp);
      el("path", { d: exps.map((r, i) => `${i === 0 ? "M" : "L"} ${x2(pcs[r[0]][1]).toFixed(1)} ${yZ(r[4]).toFixed(1)}`).join(" "), fill: "none", stroke: "#1e7a46", "stroke-width": 2.2 }, svgExp);
      svgPillLabel(svgExp, x2(1.05), yNu(2.38), "ν (left axis)", { fill: "#6d2875", bg: "rgba(255,255,255,0.92)", "font-size": 8.4 });
      svgPillLabel(svgExp, x2(1.05), yZ(0.28), "z (right axis)", { fill: "#1e7a46", bg: "rgba(255,255,255,0.92)", "font-size": 8.4 });

      const curE = exps[jSel];
      el("line", { x1: x2(curPc[1]), y1: pad2.t, x2: x2(curPc[1]), y2: pad2.t + ph2, stroke: "#b33b44", "stroke-dasharray": "3 3", "stroke-width": 1.3 }, svgExp);
      el("circle", { cx: x2(curPc[1]), cy: yNu(curE[1]), r: 4.2, fill: "#6d2875", stroke: "#fff", "stroke-width": 1.2 }, svgExp);
      el("circle", { cx: x2(curPc[1]), cy: yZ(curE[4]), r: 4.2, fill: "#1e7a46", stroke: "#fff", "stroke-width": 1.2 }, svgExp);
      el("rect", { x: pad2.l, y: pad2.t, width: pw2, height: ph2, fill: "none", stroke: "#475569", "stroke-width": 1 }, svgExp);
      svgText(svgExp, pad2.l + pw2 / 2, H - 5, "Rewiring angle θ  (j = 0…49)", { "text-anchor": "middle", "font-size": 9.5, fill: "#16202c" });
      svgText(svgExp, 14, pad2.t + ph2 / 2, "ν", { "text-anchor": "middle", "font-size": 10.5, "font-weight": 700, fill: "#6d2875" });
      svgText(svgExp, W - 13, pad2.t + ph2 / 2, "z", { "text-anchor": "middle", "font-size": 10.5, "font-weight": 700, fill: "#1e7a46" });

      // λ₂ gain inset
      if (svgLam && labs.fig4a_inset) {
        clear(svgLam);
        svgLam.setAttribute("viewBox", "0 0 408 190");
        const p3 = { l: 48, r: 16, t: 18, b: 36 };
        const w3 = 408 - p3.l - p3.r;
        const h3 = 190 - p3.t - p3.b;
        const lx = (j) => p3.l + (j / 49) * w3;
        const maxGain = Math.max(...(labs.fig4a_inset["256"] || []).map((q) => q[1]), 10);
        const ly = (g) => p3.t + h3 - (Math.log10(Math.max(1, g)) / Math.log10(maxGain * 1.15)) * h3;
        for (const gv of [1, 10, 100]) {
          if (gv <= maxGain * 1.1) {
            el("line", { x1: p3.l, y1: ly(gv), x2: p3.l + w3, y2: ly(gv), stroke: "#e6ebf1" }, svgLam);
            svgText(svgLam, p3.l - 6, ly(gv) + 3, `${gv}×`, { "text-anchor": "end", "font-size": 8.9, fill: "#4b5c6e" });
          }
        }
        [["64", "#7dd3fc"], ["128", "#0284c7"], ["256", "#0f3f72"]].forEach(([ns, col]) => {
          const pts = labs.fig4a_inset[ns] || [];
          if (pts.length) el("path", { d: pts.map((q, i) => `${i === 0 ? "M" : "L"} ${lx(q[0]).toFixed(1)} ${ly(q[1]).toFixed(1)}`).join(" "), fill: "none", stroke: col, "stroke-width": 2 }, svgLam);
        });
        el("line", { x1: lx(jSel), y1: p3.t, x2: lx(jSel), y2: p3.t + h3, stroke: "#b33b44", "stroke-dasharray": "3 3", "stroke-width": 1.2 }, svgLam);
        el("rect", { x: p3.l, y: p3.t, width: w3, height: h3, fill: "none", stroke: "#475569", "stroke-width": 1 }, svgLam);
        svgText(svgLam, p3.l + w3 - 6, p3.t + h3 - 10, "n = 64 (light) → 256 (dark)", { "text-anchor": "end", "font-size": 8.5, fill: "#0f3f72", "font-weight": 600 });
        svgText(svgLam, p3.l + w3 / 2, 184, "Angle step j (0 = ring, 49 = β = 1)", { "text-anchor": "middle", "font-size": 9.3, fill: "#16202c" });
        const yl3 = svgText(svgLam, 13, p3.t + h3 / 2, "λ₂(θ) / λ₂(0)", { "text-anchor": "middle", "font-size": 9.3, fill: "#16202c" });
        yl3.setAttribute("transform", `rotate(-90 13 ${p3.t + h3 / 2})`);
      }

      const g256 = (labs.fig4a_inset["256"] || []).find((x) => x[0] === jSel);
      valEl.textContent = `j = ${jSel} · β = ${curPc[2].toFixed(3)}`;
      statsEl.innerHTML = [
        `<span class="stat-chip">θ: <strong>${curPc[1].toFixed(3)} rad</strong></span>`,
        `<span class="stat-chip">p_c: <strong>${curPc[3].toFixed(4)}</strong></span>`,
        `<span class="stat-chip">ν: <strong style="color:#6d2875">${curE[1].toFixed(2)}</strong></span>`,
        `<span class="stat-chip">z: <strong style="color:#1e7a46">${curE[4].toFixed(2)}</strong></span>`,
        g256 ? `<span class="stat-chip">λ₂ gain (n = 256): <strong>${g256[1].toFixed(1)}×</strong></span>` : "",
      ].join("");
    }

    function drawCollapse() {
      if (!svgCol || !labs.fig4_collapse) return;
      const d = labs.fig4_collapse[colBeta];
      if (!d) return;
      const W = 408;
      const H = 190;
      const pad = { l: 48, r: 16, t: 18, b: 36 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;

      clear(svgCol);
      svgCol.setAttribute("viewBox", `0 0 ${W} ${H}`);
      const sizes = ["64", "128", "256", "512", "1024"];
      const allPts = sizes.flatMap((ns) => d.pts[ns] || []);
      const xs = allPts.map((q) => (colMode === "x" ? q[1] : q[0]));
      const ys = allPts.map((q) => (colMode === "x" ? Math.log10(Math.max(1e-3, q[2])) : q[3]));
      const xMin = Math.min(...xs);
      const xMax = Math.max(...xs);
      const yLo = Math.min(...ys);
      const yHi = Math.max(...ys);
      const ySpan = yHi - yLo || 1;
      const yMin = yLo - ySpan * 0.08;
      const yMax = yHi + ySpan * 0.16;
      const xOf = (v) => pad.l + ((v - xMin) / (xMax - xMin || 1)) * pw;
      const yOf = (v) => pad.t + ph - ((v - yMin) / (yMax - yMin || 1)) * ph;

      const pcLine = colMode === "x" ? 0 : d.p_c;
      el("line", { x1: xOf(pcLine), y1: pad.t, x2: xOf(pcLine), y2: pad.t + ph, stroke: "#b33b44", "stroke-dasharray": "4 3", "stroke-width": 1.2 }, svgCol);
      svgPillLabel(svgCol, xOf(pcLine), pad.t + 12, colMode === "x" ? "x = 0" : `p_c = ${d.p_c.toFixed(3)}`, { fill: "#b33b44", bg: "rgba(255,255,255,0.92)", "font-size": 8.2 });

      const palette = colBeta === "b0" ? ["#93c5fd", "#60a5fa", "#3b82f6", "#1d4ed8", "#1e3a8a"] : ["#fca5a5", "#f87171", "#ef4444", "#b91c1c", "#7f1d1d"];
      sizes.forEach((ns, idx) => {
        const pts = d.pts[ns] || [];
        if (!pts.length) return;
        pts.forEach((q) => {
          const xv = colMode === "x" ? q[1] : q[0];
          const yv = colMode === "x" ? Math.log10(Math.max(1e-3, q[2])) : q[3];
          el("circle", { cx: xOf(xv), cy: yOf(yv), r: 2.3, fill: palette[idx], opacity: 0.9 }, svgCol);
        });
      });

      el("rect", { x: pad.l, y: pad.t, width: pw, height: ph, fill: "none", stroke: "#475569", "stroke-width": 1 }, svgCol);
      svgText(svgCol, pad.l + pw / 2, H - 5, colMode === "x" ? "Rescaled x = (δ + bδ²) n^(1/ν)" : `Measurement rate p (${colBeta === "b0" ? "β = 0" : "β = 1"})`, { "text-anchor": "middle", "font-size": 9.3, fill: "#16202c" });
      const yl = svgText(svgCol, 13, pad.t + ph / 2, colMode === "x" ? "log₁₀[med τ₁ / (nᶻ exp(n⁻ω G))]" : "ln(med τ₁)", { "text-anchor": "middle", "font-size": 8.2, fill: "#16202c" });
      yl.setAttribute("transform", `rotate(-90 13 ${pad.t + ph / 2})`);
      svgText(svgCol, pad.l + pw - 6, pad.t + 14, colMode === "x" ? "Log scale: sizes collapse!" : "5 of 9 sizes shown", { "text-anchor": "end", "font-size": 8.2, "font-weight": 600, fill: "#334155" });
    }

    slider.addEventListener("input", () => drawAll(parseInt(slider.value, 10)));
    presets.forEach((btn) => {
      btn.addEventListener("click", () => {
        const j = parseInt(btn.getAttribute("data-lab6-j"), 10);
        slider.value = String(j);
        drawAll(j);
      });
    });
    if (btnColX && btnColP) {
      btnColX.addEventListener("click", () => {
        colMode = "x";
        btnColX.classList.add("active");
        btnColP.classList.remove("active");
        drawCollapse();
      });
      btnColP.addEventListener("click", () => {
        colMode = "p";
        btnColP.classList.add("active");
        btnColX.classList.remove("active");
        drawCollapse();
      });
    }
    if (btnB0 && btnB1) {
      btnB0.addEventListener("click", () => {
        colBeta = "b0";
        btnB0.classList.add("active");
        btnB1.classList.remove("active");
        drawCollapse();
      });
      btnB1.addEventListener("click", () => {
        colBeta = "b1";
        btnB1.classList.add("active");
        btnB0.classList.remove("active");
        drawCollapse();
      });
    }
    drawAll(0);
    drawCollapse();
  }

  window.SWMIPT_INIT_LABS = function (labs) {
    initLab1(labs);
    initLab2Circuit();
    initLab2Map(labs);
    initLab3(labs);
    initLab4(labs);
    initLab5(labs);
    initLab6(labs);
  };
})();
