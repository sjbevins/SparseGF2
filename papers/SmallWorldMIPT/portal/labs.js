/* Faithful interactive paper base figures for arXiv:2611.31224.
 * Pure SVG + DOM, zero external dependencies, driven by window.SWMIPT_CATALOG.labs.
 */
(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const INK = "#1c1c1c";
  const FONT_SERIF = 'Georgia, "Times New Roman", Cambria, serif';

  // Exact paper palette
  const BETA0 = "#2079e0";
  const BETA1 = "#ef4f5a";
  const RING_GRAPH = "#185ba8";
  const REWIRED_GRAPH = "#b33b44";
  const NODE_NAVY = "#273445";
  const NU_COLOR = "#762a83";
  const Z_COLOR = "#1b7837";
  const CYAN = "#5db6e6";
  const MAGENTA = "#e2489e";
  const BELOW_MAP = "#b3d2ee";
  const NO_CODE = "#d2d2d2";
  const HATCH_COLOR = "#8c8c8c";

  const SIZES_S1 = [64, 96, 128, 160, 192, 224, 256, 512, 1024];
  const SIZES_2B = [96, 128, 160, 192, 224, 256];
  const SIZES_3 = [256, 512, 1024, 2048, 4096];
  const SIZES_S7A = [64, 96, 128, 160, 192, 224, 256, 384, 512];
  const SIZES_S8 = [64, 96, 128, 160, 192, 224, 256, 512, 1024];
  const ANGLES_7 = ["0", "10", "13", "18", "23", "30", "49"];
  const ANGLE_COLORS = {
    "0": "#2079e0",
    "10": "#656ee6",
    "13": "#9063df",
    "18": "#b259cc",
    "23": "#ce51ae",
    "30": "#e34c87",
    "49": "#ef4f5a",
  };

  // Colormap lookup tables (16 RGB stops matching Matplotlib)
  const STOPS_INFERNO86 = [
    [0, 0, 4], [12, 7, 38], [33, 12, 74], [58, 9, 99],
    [84, 15, 109], [108, 24, 110], [132, 32, 107], [156, 40, 101],
    [179, 50, 91], [200, 62, 77], [218, 78, 60], [233, 98, 41],
    [244, 121, 24], [250, 148, 7], [252, 178, 19], [247, 209, 61],
  ];
  const STOPS_VIRIDIS = [
    [68, 1, 84], [72, 24, 106], [71, 45, 123], [66, 64, 134],
    [59, 82, 139], [51, 99, 141], [44, 114, 142], [38, 130, 142],
    [33, 145, 140], [31, 160, 136], [40, 174, 128], [62, 188, 116],
    [94, 201, 98], [132, 212, 75], [173, 220, 48], [216, 226, 25],
  ];
  const STOPS_YLORBR = [
    [255, 255, 229], [255, 248, 196], [254, 237, 168], [254, 221, 131],
    [254, 202, 92], [254, 181, 66], [253, 158, 46], [250, 136, 32],
    [241, 114, 22], [228, 94, 12], [211, 76, 6], [190, 62, 4],
    [167, 50, 4], [143, 41, 4], [120, 34, 4], [102, 37, 6],
  ];
  const STOPS_CIVIDIS = [
    [0, 32, 77], [0, 45, 103], [19, 57, 110], [43, 68, 110],
    [62, 79, 108], [79, 90, 108], [94, 101, 110], [110, 112, 113],
    [126, 123, 116], [142, 135, 118], [159, 147, 118], [177, 159, 116],
    [195, 173, 111], [214, 187, 103], [234, 202, 90], [253, 231, 37],
  ];

  function sampleStops(stops, t) {
    const c = Math.max(0, Math.min(1, t));
    const idx = c * (stops.length - 1);
    const i0 = Math.floor(idx);
    const i1 = Math.min(stops.length - 1, i0 + 1);
    const f = idx - i0;
    const r = Math.round(stops[i0][0] + (stops[i1][0] - stops[i0][0]) * f);
    const g = Math.round(stops[i0][1] + (stops[i1][1] - stops[i0][1]) * f);
    const b = Math.round(stops[i0][2] + (stops[i1][2] - stops[i0][2]) * f);
    return `rgb(${r},${g},${b})`;
  }

  const cmapInferno86 = (t) => sampleStops(STOPS_INFERNO86, t);
  const cmapViridis = (t) => sampleStops(STOPS_VIRIDIS, t);
  const cmapYlOrBr = (t) => sampleStops(STOPS_YLORBR, t);
  const cmapCividis = (t) => sampleStops(STOPS_CIVIDIS, t);

  function hexToRgb(color) {
    if (String(color).startsWith("rgb")) {
      const m = String(color).match(/\d+/g);
      return m ? [Number(m[0]), Number(m[1]), Number(m[2])] : [0, 0, 0];
    }
    const h = String(color).replace("#", "");
    return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
  }

  function lerpHex(c0, c1, t) {
    const a = hexToRgb(c0);
    const b = hexToRgb(c1);
    const f = Math.max(0, Math.min(1, t));
    const r = Math.round(a[0] + (b[0] - a[0]) * f);
    const g = Math.round(a[1] + (b[1] - a[1]) * f);
    const bl = Math.round(a[2] + (b[2] - a[2]) * f);
    return `rgb(${r},${g},${bl})`;
  }

  function tintWhite(hex, share) {
    const [r, g, b] = hexToRgb(hex);
    const toH = (v) => Math.round(255 - share * (255 - v)).toString(16).padStart(2, "0");
    return `#${toH(r)}${toH(g)}${toH(b)}`;
  }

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

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function setMathHtml(node, html) {
    if (!node) return;
    node.innerHTML = html;
    if (typeof window.SWMIPT_RENDER_MATH === "function") {
      window.SWMIPT_RENDER_MATH(node);
    }
  }

  function svgText(parent, x, y, text, opts) {
    const t = el(
      "text",
      Object.assign({ x, y, "font-family": FONT_SERIF, "font-size": 10.5, fill: INK }, opts || {}),
      parent
    );
    t.textContent = text;
    return t;
  }

  // Structured math tspan renderer: tokens = [[text, style], ...]
  // style: "r" upright, "i" italic, "sub" upright sub, "isub" italic sub, "sup" upright sup, "isup" italic sup
  function svgMath(parent, x, y, tokens, opts) {
    const o = Object.assign({ "font-family": FONT_SERIF, "font-size": 10.2, fill: INK }, opts || {});
    const baseSize = Number(o["font-size"]) || 10.2;
    const t = el("text", Object.assign({ x, y }, o), parent);
    let curShift = 0;
    const shiftOf = (style) => {
      if (style === "sub" || style === "isub") return baseSize * 0.24;
      if (style === "sup" || style === "isup") return -baseSize * 0.36;
      return 0;
    };
    for (const [txt, styleRaw] of tokens) {
      const style = styleRaw || "r";
      const nextShift = shiftOf(style);
      const dy = nextShift - curShift;
      curShift = nextShift;
      const attrs = {};
      if (Math.abs(dy) > 1e-3) attrs.dy = dy.toFixed(2);
      if (style === "sub" || style === "isub" || style === "sup" || style === "isup") {
        attrs["font-size"] = (baseSize * 0.72).toFixed(2);
      }
      if (style === "i" || style === "isub" || style === "isup") {
        attrs["font-style"] = "italic";
      } else {
        attrs["font-style"] = "normal";
      }
      const sp = el("tspan", attrs, t);
      sp.textContent = txt;
    }
    return t;
  }

  function fmtSciLatex(v) {
    if (!Number.isFinite(v)) return "\\text{---}";
    if (v === 0) return "0";
    const exp = Math.floor(Math.log10(Math.abs(v)));
    const mant = v / Math.pow(10, exp);
    if (exp >= -2 && exp <= 1) return v.toPrecision(3);
    return `${mant.toFixed(2)} \\times 10^{${exp}}`;
  }

  function addClip(svg, id, pad, pw, ph) {
    const defs = svg.querySelector("defs") || el("defs", {}, svg);
    const cp = el("clipPath", { id }, defs);
    el("rect", { x: pad.l, y: pad.t, width: pw, height: ph }, cp);
    return `url(#${id})`;
  }

  function addHatchDef(svg, id) {
    const defs = svg.querySelector("defs") || el("defs", {}, svg);
    const pat = el("pattern", {
      id,
      width: 5.5,
      height: 5.5,
      patternUnits: "userSpaceOnUse",
      patternTransform: "rotate(45)",
    }, defs);
    el("rect", { width: 5.5, height: 5.5, fill: NO_CODE }, pat);
    el("line", { x1: 0, y1: 0, x2: 0, y2: 5.5, stroke: HATCH_COLOR, "stroke-width": 0.9 }, pat);
    return `url(#${id})`;
  }

  function drawFrame(svg, pad, pw, ph, opts) {
    const o = opts || {};
    el("rect", {
      x: pad.l,
      y: pad.t,
      width: pw,
      height: ph,
      fill: o.fill || "#ffffff",
      stroke: o.stroke || INK,
      "stroke-width": 0.9,
    }, svg);
  }

  function drawTick(svg, x, y, side, len, stroke) {
    const s = stroke || INK;
    if (side === "b") el("line", { x1: x, y1: y, x2: x, y2: y - len, stroke: s, "stroke-width": 0.8 }, svg);
    if (side === "t") el("line", { x1: x, y1: y, x2: x, y2: y + len, stroke: s, "stroke-width": 0.8 }, svg);
    if (side === "l") el("line", { x1: x, y1: y, x2: x + len, y2: y, stroke: s, "stroke-width": 0.8 }, svg);
    if (side === "r") el("line", { x1: x, y1: y, x2: x - len, y2: y, stroke: s, "stroke-width": 0.8 }, svg);
  }

  function drawInwardTicks(svg, pad, pw, ph, xTicks, yTicks, opts) {
    const o = opts || {};
    const len = o.len || 3.8;
    const minLen = 2.1;
    if (xTicks) {
      for (const tk of xTicks) {
        if (tk.pos < pad.l - 0.5 || tk.pos > pad.l + pw + 0.5) continue;
        drawTick(svg, tk.pos, pad.t + ph, "b", tk.minor ? minLen : len);
        if (o.topTicks !== false) drawTick(svg, tk.pos, pad.t, "t", tk.minor ? minLen : len);
        if (tk.tokens) {
          svgMath(svg, tk.pos, pad.t + ph + 13, tk.tokens, {
            "text-anchor": tk.anchor || "middle",
            "font-size": 9.3,
            fill: tk.color || INK,
          });
        } else if (tk.label !== undefined) {
          svgText(svg, tk.pos, pad.t + ph + 13, tk.label, {
            "text-anchor": tk.anchor || "middle",
            "font-size": 9.3,
            fill: tk.color || INK,
          });
        }
      }
    }
    if (yTicks) {
      for (const tk of yTicks) {
        if (tk.pos < pad.t - 0.5 || tk.pos > pad.t + ph + 0.5) continue;
        drawTick(svg, pad.l, tk.pos, "l", tk.minor ? minLen : len, o.leftColor);
        if (o.rightTicks !== false) drawTick(svg, pad.l + pw, tk.pos, "r", tk.minor ? minLen : len, o.rightColor);
        if (tk.tokens) {
          svgMath(svg, pad.l - 5, tk.pos + 3.2, tk.tokens, {
            "text-anchor": "end",
            "font-size": 9.3,
            fill: tk.color || o.leftColor || INK,
          });
        } else if (tk.label !== undefined) {
          svgText(svg, pad.l - 5, tk.pos + 3.2, tk.label, {
            "text-anchor": "end",
            "font-size": 9.3,
            fill: tk.color || o.leftColor || INK,
          });
        }
      }
    }
  }

  function logTicksBetween(minV, maxV, mapFn, majorFilter) {
    const out = [];
    const e0 = Math.floor(Math.log10(minV));
    const e1 = Math.ceil(Math.log10(maxV));
    for (let e = e0; e <= e1; e++) {
      const base = Math.pow(10, e);
      if (base >= minV * 0.999 && base <= maxV * 1.001) {
        const show = !majorFilter || majorFilter(base, e);
        let tokens;
        if (show) {
          if (e === 0) tokens = [["1", "r"]];
          else if (e === 1) tokens = [["10", "r"]];
          else tokens = [["10", "r"], [String(e).replace("-", "−"), "sup"]];
        }
        out.push({ pos: mapFn(base), minor: false, tokens });
      }
      for (let m = 2; m <= 9; m++) {
        const v = m * base;
        if (v > minV && v < maxV) out.push({ pos: mapFn(v), minor: true });
      }
    }
    return out;
  }

  function drawDualThetaAxis(svg, pad, pw, ph, xOfTheta, includeBetaTop) {
    const ticks = [
      [0, "0"],
      [Math.PI / 8, "π/8"],
      [Math.PI / 4, "π/4"],
      [(3 * Math.PI) / 8, "3π/8"],
      [Math.PI / 2, "π/2"],
    ];
    for (const [th, lbl] of ticks) {
      const x = xOfTheta(th);
      drawTick(svg, x, pad.t + ph, "b", 3.8);
      if (!includeBetaTop) drawTick(svg, x, pad.t, "t", 3.8);
      svgText(svg, x, pad.t + ph + 13, lbl, { "text-anchor": "middle", "font-size": 9.3 });
    }
    svgMath(svg, pad.l + pw / 2, pad.t + ph + 26, [["θ", "i"]], { "text-anchor": "middle", "font-size": 10.5 });

    if (includeBetaTop) {
      const bTicks = [
        [0, "0"],
        [0.1, "0.1"],
        [0.5, "0.5"],
        [1, "1"],
      ];
      for (const [b, lbl] of bTicks) {
        const th = Math.asin(Math.sqrt(b));
        const x = xOfTheta(th);
        drawTick(svg, x, pad.t, "t", 3.8);
        svgText(svg, x, pad.t - 4.5, lbl, { "text-anchor": "middle", "font-size": 8.9 });
      }
      svgMath(svg, pad.l + pw / 2, pad.t - 18.5, [["β", "i"]], { "text-anchor": "middle", "font-size": 10 });
    }
  }

  function drawColorbar(svg, x, y, w, h, cmapFn, ticks, titleTokens, opts) {
    const o = opts || {};
    const nSteps = 64;
    const stepH = h / nSteps;
    for (let i = 0; i < nSteps; i++) {
      const frac = 1 - (i + 0.5) / nSteps;
      el("rect", {
        x,
        y: y + i * stepH,
        width: w,
        height: stepH + 0.6,
        fill: cmapFn(frac),
        stroke: "none",
      }, svg);
    }
    if (o.underColor) {
      const tri = `${x},${y + h} ${x + w},${y + h} ${x + w / 2},${y + h + 6}`;
      el("polygon", { points: tri, fill: o.underColor, stroke: INK, "stroke-width": 0.7 }, svg);
    }
    el("rect", { x, y, width: w, height: h, fill: "none", stroke: INK, "stroke-width": 0.8 }, svg);
    for (const [frac, tok] of ticks) {
      const ty = y + (1 - frac) * h;
      el("line", { x1: x + w, y1: ty, x2: x + w + 2.8, y2: ty, stroke: INK, "stroke-width": 0.75 }, svg);
      if (Array.isArray(tok)) {
        svgMath(svg, x + w + 5, ty + 3, tok, { "font-size": 8.6 });
      } else {
        svgText(svg, x + w + 5, ty + 3, tok, { "font-size": 8.6 });
      }
    }
    if (titleTokens) {
      svgMath(svg, x + w + 4, y - 8, titleTokens, { "text-anchor": "end", "font-size": 8.5 });
    }
  }

  function geomEdges(vals, firstEdge, lastEdge) {
    const e = new Array(vals.length + 1);
    e[0] = firstEdge;
    for (let i = 1; i < vals.length; i++) e[i] = Math.sqrt(vals[i - 1] * vals[i]);
    e[vals.length] = lastEdge;
    return e;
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
    const ring = [];
    for (let i = 0; i < n; i++) {
      ring.push([i, (i + 1) % n]);
      ring.push([i, (i + 2) % n]);
    }
    const adj = Array.from({ length: n }, () => new Set());
    for (const [u, v] of ring) {
      adj[u].add(v);
      adj[v].add(u);
    }
    const rng = makeRng(20261020);
    const out = [];
    for (const [u, v] of ring) {
      if (rng() < beta) {
        const cands = [];
        for (let w = 0; w < n; w++) {
          if (w !== u && !adj[u].has(w)) cands.push(w);
        }
        if (cands.length > 0) {
          const w = cands[Math.floor(rng() * cands.length)];
          adj[u].delete(v);
          adj[v].delete(u);
          adj[u].add(w);
          adj[w].add(u);
          out.push([u, w, 1]);
          continue;
        }
      }
      out.push([u, v, 0]);
    }
    return out;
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

  function toggleGroupActive(nodes, predicate) {
    nodes.forEach((n) => n.classList.toggle("active", predicate(n)));
  }

  function bindSizeToggle(nodes, fullList, onChange) {
    let selected = new Set(fullList);
    const sync = () => {
      const isAll = selected.size === fullList.length;
      nodes.forEach((btn) => {
        const v = btn.dataset.val;
        if (v === "all") btn.classList.toggle("active", isAll);
        else btn.classList.toggle("active", !isAll && selected.has(Number(v)));
      });
    };
    nodes.forEach((btn) => {
      btn.addEventListener("click", () => {
        const v = btn.dataset.val;
        if (v === "all") {
          selected = new Set(fullList);
        } else {
          const n = Number(v);
          if (selected.size === fullList.length) {
            selected = new Set([n]);
          } else if (selected.has(n) && selected.size > 1) {
            selected.delete(n);
          } else {
            selected.add(n);
          }
        }
        sync();
        onChange(selected);
      });
    });
    sync();
    return () => selected;
  }

  function s1BlueColor(n) {
    const idx = SIZES_S1.indexOf(n);
    const t = idx >= 0 ? idx / (SIZES_S1.length - 1) : 0.5;
    return lerpHex("#8ec2e2", "#08306b", t);
  }

  // ---- Lab 1: Fig. 1(a) curved-Bezier W(16, beta) + Fig. S1 graph invariants ----
  function initLab1(labs) {
    const svg = document.getElementById("lab1-svg");
    const svgS1 = document.getElementById("lab1-s1-svg");
    const slider = document.getElementById("lab1-theta");
    const valEl = document.getElementById("lab1-theta-val");
    const statsEl = document.getElementById("lab1-stats");
    const presets = document.querySelectorAll("[data-lab1-beta]");
    const metricBtns = document.querySelectorAll("[data-lab1-metric]");
    const sizeBtns = Array.from(document.querySelectorAll("[data-lab1-n]")).map((b) => {
      b.dataset.val = b.dataset.lab1N;
      return b;
    });
    if (!svg || !slider || !labs.fig1a_edges) return;

    const N = 16;
    const NNN_ARCH = 0.75 * (Math.cos(Math.PI / 8) - 0.8) / (2 * Math.sin(Math.PI / 8));
    const REWIRED_CTRL = 0.60;
    const PAPER_KEYS = ["0", "0.1", "0.4", "1"];
    let currentMetric = "L";
    let currentTheta = parseFloat(slider.value) * (Math.PI / 2);
    let activeSizes = new Set(SIZES_S1);

    const METRIC_META = {
      L: {
        tokens: [["L", "i"], ["(", "r"], ["β", "i"], [") / ", "r"], ["L", "i"], ["(0)", "r"]],
        log: true,
        ticks: [0.05, 0.1, 0.2, 0.5, 1],
      },
      C: {
        tokens: [["C", "i"], ["(", "r"], ["β", "i"], [") / ", "r"], ["C", "i"], ["(0)", "r"]],
        log: false,
        ticks: [0, 0.2, 0.4, 0.6, 0.8, 1],
      },
      lambda2: {
        tokens: [["λ", "i"], ["2", "sub"], ["(", "r"], ["β", "i"], [") / ", "r"], ["λ", "i"], ["2", "sub"], ["(0)", "r"]],
        log: true,
        ticks: [1, 10, 100, 1000],
      },
      diam: {
        tokens: [["diam(", "r"], ["β", "i"], [") / diam(0)", "r"]],
        log: true,
        ticks: [0.05, 0.1, 0.2, 0.5, 1],
      },
    };

    function renderGraph(edges, theta, matchedKey) {
      const beta = Math.sin(theta) * Math.sin(theta);
      const W = 280;
      const H = 266;
      const cx = W / 2;
      const cy = H / 2 + 4;
      const R = 104;
      clear(svg);
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

      const pts = Array.from({ length: N }, (_, i) => {
        const a = (2 * Math.PI * i) / N;
        return [cx + R * Math.sin(a), cy - R * Math.cos(a)];
      });

      const drawEdgeList = (flag) => {
        for (const [u, v, rew] of edges) {
          if (rew !== flag) continue;
          const color = rew ? REWIRED_GRAPH : RING_GRAPH;
          const sw = rew ? 1.85 : 1.5;
          const d = Math.min((u - v + N) % N, (v - u + N) % N);
          const p0 = pts[u];
          const p1 = pts[v];
          if (d === 1) {
            el("line", {
              x1: p0[0].toFixed(2),
              y1: p0[1].toFixed(2),
              x2: p1[0].toFixed(2),
              y2: p1[1].toFixed(2),
              stroke: color,
              "stroke-width": sw,
              "stroke-linecap": "round",
            }, svg);
            continue;
          }
          const mx = (p0[0] + p1[0]) / 2;
          const my = (p0[1] + p1[1]) / 2;
          let cpx;
          let cpy;
          if (d === 2) {
            const dx = mx - cx;
            const dy = my - cy;
            const mn = Math.hypot(dx, dy) || 1;
            const chord = Math.hypot(p0[0] - p1[0], p0[1] - p1[1]);
            cpx = mx - NNN_ARCH * chord * (dx / mn);
            cpy = my - NNN_ARCH * chord * (dy / mn);
          } else {
            cpx = cx + REWIRED_CTRL * (mx - cx);
            cpy = cy + REWIRED_CTRL * (my - cy);
          }
          el("path", {
            d: `M ${p0[0].toFixed(2)} ${p0[1].toFixed(2)} C ${cpx.toFixed(2)} ${cpy.toFixed(2)}, ${cpx.toFixed(2)} ${cpy.toFixed(2)}, ${p1[0].toFixed(2)} ${p1[1].toFixed(2)}`,
            fill: "none",
            stroke: color,
            "stroke-width": sw,
            "stroke-linecap": "round",
          }, svg);
        }
      };

      drawEdgeList(0);
      drawEdgeList(1);
      for (const [x, y] of pts) {
        el("circle", { cx: x.toFixed(2), cy: y.toFixed(2), r: 5.2, fill: NODE_NAVY }, svg);
      }

      const rewiredCount = edges.reduce((acc, e) => acc + (e[2] ? 1 : 0), 0);
      const L = meanShortestPath(N, edges);
      const C = clusteringCoeff(N, edges);
      setMathHtml(valEl, `\\(\\theta = ${(theta / Math.PI).toFixed(2)}\\pi \\cdot \\beta = ${beta.toFixed(beta < 0.01 ? 4 : 2)}\\)`);
      setMathHtml(
        statsEl,
        [
          `<span class="stat-chip">draw: <strong>${matchedKey ? "Fig. 1(a)" : "preview"}</strong></span>`,
          `<span class="stat-chip">rewired: <strong>${rewiredCount} / 32</strong></span>`,
          `<span class="stat-chip">\\(L\\): <strong>${Number.isFinite(L) ? L.toFixed(2) : "\\(\\infty\\)"}</strong></span>`,
          `<span class="stat-chip">\\(C\\): <strong>${C.toFixed(2)}</strong></span>`,
        ].join("")
      );
      toggleGroupActive(presets, (b) => matchedKey !== null && b.dataset.lab1Beta === matchedKey);
    }

    function renderS1() {
      if (!svgS1 || !labs.figS1) return;
      const meta = METRIC_META[currentMetric];
      const series = labs.figS1[currentMetric];
      const thetas = labs.figS1.thetas;
      const W = 380;
      const H = 266;
      const pad = { l: 48, r: 16, t: 34, b: 36 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;

      let yMin = Infinity;
      let yMax = -Infinity;
      for (const n of SIZES_S1) {
        const arr = series[String(n)] || [];
        for (const v of arr) {
          if (meta.log && v <= 0) continue;
          if (v < yMin) yMin = v;
          if (v > yMax) yMax = v;
        }
      }
      if (meta.log) {
        yMin = Math.max(1e-3, yMin * 0.85);
        yMax *= 1.18;
      } else {
        yMin = 0;
        yMax = 1.05;
      }

      const xOf = (th) => pad.l + (th / (Math.PI / 2)) * pw;
      const yOf = (v) =>
        meta.log
          ? pad.t + ph - ((Math.log10(Math.max(yMin, v)) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin))) * ph
          : pad.t + ph - ((v - yMin) / (yMax - yMin)) * ph;

      clear(svgS1);
      svgS1.setAttribute("viewBox", `0 0 ${W} ${H}`);
      drawFrame(svgS1, pad, pw, ph);
      const clip = addClip(svgS1, "clip-s1", pad, pw, ph);

      const g = el("g", { "clip-path": clip }, svgS1);
      for (const n of SIZES_S1) {
        if (!activeSizes.has(n)) continue;
        const arr = series[String(n)];
        if (!arr) continue;
        const d = arr.map((v, i) => `${i === 0 ? "M" : "L"} ${xOf(thetas[i]).toFixed(1)} ${yOf(v).toFixed(1)}`).join(" ");
        el("path", { d, fill: "none", stroke: s1BlueColor(n), "stroke-width": 1.6 }, g);
      }

      const cx = xOf(currentTheta);
      el("line", { x1: cx, y1: pad.t, x2: cx, y2: pad.t + ph, stroke: "#6b7280", "stroke-width": 0.9, "stroke-dasharray": "3 3" }, g);

      drawDualThetaAxis(svgS1, pad, pw, ph, xOf, true);
      const yTicks = meta.log
        ? meta.ticks
            .filter((t) => t >= yMin * 0.99 && t <= yMax * 1.01)
            .map((t) => ({
              pos: yOf(t),
              minor: false,
              tokens: t >= 100 ? [["10", "r"], [String(Math.round(Math.log10(t))), "sup"]] : [[String(t), "r"]],
            }))
        : meta.ticks.map((t) => ({ pos: yOf(t), minor: false, label: t.toFixed(1) }));
      drawInwardTicks(svgS1, pad, pw, ph, null, yTicks);

      const yl = svgMath(svgS1, 13, pad.t + ph / 2, meta.tokens, { "text-anchor": "middle", "font-size": 10.2 });
      yl.setAttribute("transform", `rotate(-90 13 ${pad.t + ph / 2})`);
    }

    function updateFromBetaKey(betaKey) {
      const b = parseFloat(betaKey);
      const theta = Math.asin(Math.sqrt(b));
      currentTheta = theta;
      slider.value = (theta / (Math.PI / 2)).toFixed(4);
      renderGraph(labs.fig1a_edges[betaKey], theta, betaKey);
      renderS1();
    }

    presets.forEach((btn) => btn.addEventListener("click", () => updateFromBetaKey(btn.dataset.lab1Beta)));
    slider.addEventListener("input", () => {
      const theta = parseFloat(slider.value) * (Math.PI / 2);
      currentTheta = theta;
      const beta = Math.sin(theta) * Math.sin(theta);
      const hit = PAPER_KEYS.find((k) => Math.abs(parseFloat(k) - beta) < 0.008) || null;
      renderGraph(hit ? labs.fig1a_edges[hit] : buildDemoWS(N, beta), theta, hit);
      renderS1();
    });
    metricBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        currentMetric = btn.dataset.lab1Metric;
        toggleGroupActive(metricBtns, (b) => b.dataset.lab1Metric === currentMetric);
        renderS1();
      });
    });
    bindSizeToggle(sizeBtns, SIZES_S1, (sel) => {
      activeSizes = sel;
      renderS1();
    });
    toggleGroupActive(metricBtns, (b) => b.dataset.lab1Metric === currentMetric);
    updateFromBetaKey("0.1");
  }

  // ---- Lab 2: Fig. 1(b) schematic + Fig. 1(c) / Fig. S2 maps ----
  function initLab2(labs) {
    const svgC = document.getElementById("lab2-circuit-svg");
    const svgM = document.getElementById("lab2-svg");
    const readout = document.getElementById("lab2-readout");
    const pSlider = document.getElementById("lab2-p");
    const pVal = document.getElementById("lab2-p-val");
    const betaBtns = document.querySelectorAll("[data-lab2-beta]");
    const obsBtns = document.querySelectorAll("[data-lab2-obs]");
    const curvesChk = document.getElementById("lab2-curves");
    if (!svgM || !labs.figS2) return;

    let currentBeta = "1";
    let currentObs = "d_cont";
    let currentP = pSlider ? parseFloat(pSlider.value) : 0.2;

    const WIRES = [123.1, 152.5, 181.25, 210.6, 240.0, 269.4, 298.75, 327.5, 356.9, 385.6];
    const GATES_B1 = [
      [656.1, 255.1, 313.6], [658.1, 123.1, 182.1], [667.0, 354.4, 384.0], [680.0, 204.1, 263.0],
      [702.9, 191.1, 337.9], [719.5, 306.8, 365.2], [728.5, 127.7, 185.4], [732.9, 255.0, 284.9],
      [746.4, 355.6, 384.4], [750.9, 152.0, 210.3], [762.2, 255.1, 284.9], [781.6, 180.2, 326.9],
      [804.9, 177.1, 206.3], [806.9, 238.8, 384.6], [829.7, 355.5, 384.5], [833.8, 119.1, 177.1],
      [842.7, 269.0, 327.0], [868.3, 151.9, 181.1], [868.3, 239.8, 385.4], [888.2, 355.4, 384.5],
      [895.1, 210.5, 268.9], [914.4, 122.1, 181.1], [920.0, 239.9, 356.9],
    ];
    const GATES_B0 = [
      [658.1, 123.1, 152.5], [662.0, 181.25, 210.6], [667.0, 240.0, 269.4], [667.0, 327.5, 356.9],
      [690.0, 152.5, 181.25], [696.0, 210.6, 240.0], [702.0, 298.75, 327.5], [708.0, 356.9, 385.6],
      [730.0, 123.1, 181.25], [736.0, 240.0, 298.75], [742.0, 327.5, 356.9],
      [766.0, 152.5, 210.6], [774.0, 269.4, 327.5], [782.0, 356.9, 385.6],
      [808.0, 123.1, 152.5], [812.0, 181.25, 240.0], [820.0, 298.75, 327.5],
      [844.0, 152.5, 181.25], [850.0, 240.0, 269.4], [856.0, 327.5, 385.6],
      [884.0, 123.1, 181.25], [892.0, 210.6, 269.4], [916.0, 298.75, 356.9],
    ];
    const CROSSES = [
      [298.2, 678.0, 0.06], [152.1, 695.2, 0.09], [223.0, 726.8, 0.12], [327.0, 745.6, 0.15],
      [356.1, 783.6, 0.18], [148.5, 790.5, 0.21], [235.1, 827.2, 0.25], [211.0, 856.3, 0.29],
      [152.0, 893.2, 0.34], [327.2, 893.3, 0.39], [269.0, 690.0, 0.44], [385.0, 725.0, 0.49],
      [181.0, 868.0, 0.54], [298.0, 812.0, 0.59], [240.0, 760.0, 0.63],
    ];

    function renderCircuit() {
      if (!svgC) return;
      clear(svgC);
      svgC.setAttribute("viewBox", "0 525 590 568");

      svgText(svgC, 66, 560, "Q", { "text-anchor": "middle", "font-size": 24, "font-style": "italic", fill: "#5a8bcb" });
      svgText(svgC, 125, 560, "=", { "text-anchor": "middle", "font-size": 23, fill: "#5a8bcb" });
      svgText(svgC, 190, 560, "Ā", { "text-anchor": "middle", "font-size": 24, "font-style": "italic", fill: "#5a8bcb" });
      svgText(svgC, 262, 560, "+", { "text-anchor": "middle", "font-size": 23, fill: "#5a8bcb" });
      svgText(svgC, 334, 560, "A", { "text-anchor": "middle", "font-size": 24, "font-style": "italic", fill: "#5a8bcb" });
      svgText(svgC, 509, 560, "R", { "text-anchor": "middle", "font-size": 24, "font-style": "italic", fill: "#5c4a9e" });

      for (const [xa, xb] of [[110.6, 279.4], [286.25, 396.9]]) {
        el("polyline", { points: `${xa},594.25 ${xa},579.25 ${xb},579.25 ${xb},594.25`, fill: "none", stroke: "#5a8bcb", "stroke-width": 4.2 }, svgC);
      }
      for (const x of WIRES) {
        el("line", { x1: x, y1: 605.5, x2: x, y2: 641.75, stroke: INK, "stroke-width": 3 }, svgC);
      }

      const drawTube = (xL, xR, yTurn, depth) => {
        const rx = (xR - xL) / 2;
        el("path", {
          d: `M ${xL} 941.75 L ${xL} ${yTurn} A ${rx} ${depth} 0 0 0 ${xR} ${yTurn} L ${xR} 605.5`,
          fill: "none",
          stroke: INK,
          "stroke-width": 3.2,
          "stroke-linejoin": "round",
        }, svgC);
      };
      drawTube(386.25, 463.75, 966.75, 38.75);
      drawTube(357.5, 481.25, 959.2, 61.9);
      drawTube(123.1, 565.6, 975.0, 105.5);
      svgText(svgC, 522, 616, "···", { "text-anchor": "middle", "font-size": 22 });

      el("rect", { x: 105, y: 641.75, width: 300, height: 300, fill: "#e8f3f6", stroke: INK, "stroke-width": 4 }, svgC);
      const gates = currentBeta === "1" ? GATES_B1 : GATES_B0;
      for (const [y, a, b] of gates) {
        el("line", { x1: a, y1: y, x2: b, y2: y, stroke: "#4e7bb5", "stroke-width": 3.6 }, svgC);
        el("circle", { cx: a, cy: y, r: 5.6, fill: NODE_NAVY }, svgC);
        el("circle", { cx: b, cy: y, r: 5.6, fill: NODE_NAVY }, svgC);
      }
      for (const [x, y, thr] of CROSSES) {
        if (thr > currentP) continue;
        el("line", { x1: x - 8.6, y1: y - 8.6, x2: x + 8.6, y2: y + 8.6, stroke: "#cd4a3d", "stroke-width": 4.4 }, svgC);
        el("line", { x1: x - 8.6, y1: y + 8.6, x2: x + 8.6, y2: y - 8.6, stroke: "#cd4a3d", "stroke-width": 4.4 }, svgC);
      }
      svgText(svgC, 247, 974, "···", { "text-anchor": "middle", "font-size": 22 });
      svgText(svgC, 24, 669, "p", { "text-anchor": "middle", "font-size": 25, "font-style": "italic", fill: "#cd4a3d" });
      el("line", { x1: 42, y1: 669, x2: 137, y2: 688, stroke: "#cd4a3d", "stroke-width": 3 }, svgC);
      svgText(svgC, 25, 804, "T", { "text-anchor": "middle", "font-size": 25, "font-style": "italic" });
      el("line", { x1: 69, y1: 722, x2: 69, y2: 914, stroke: INK, "stroke-width": 3.6 }, svgC);
      el("polygon", { points: "69,713 62,729 76,729", fill: INK }, svgC);
      el("polygon", { points: "69,923 62,907 76,907", fill: INK }, svgC);
      svgText(svgC, 58, 983, "β", { "text-anchor": "middle", "font-size": 25, "font-style": "italic" });
      el("line", { x1: 84, y1: 972, x2: 153, y2: 927, stroke: "#4e7bb5", "stroke-width": 3 }, svgC);
    }

    const aliveLookup = new Map();
    if (labs.fig1c_map && labs.fig1c_map.cells) {
      for (const [pv, tv, av] of labs.fig1c_map.cells) {
        aliveLookup.set(`${pv.toFixed(2)}_${tv}`, av);
      }
    }

    function renderMap() {
      const obsKey = currentObs === "d_cont" ? "d" : currentObs;
      const mapData = labs.figS2[`b${currentBeta}_${obsKey}`];
      if (!mapData) return;

      const isPhi = currentObs === "phi";
      const tMax = isPhi ? 1000 : 4096;
      const pMin = 0.0475;
      const pMax = 0.9525;
      const W = 384;
      const H = 290;
      const pad = { l: 48, r: 58, t: 24, b: 36 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;

      const xOf = (t) => pad.l + (Math.log10(t) / Math.log10(tMax)) * pw;
      const yOf = (p) => pad.t + ph - ((Math.log10(p) - Math.log10(pMin)) / (Math.log10(pMax) - Math.log10(pMin))) * ph;

      const rates = mapData.rates;
      const depths = mapData.depths;
      const tEdges = geomEdges(depths, 1, tMax);
      const pEdges = geomEdges(rates, pMin, pMax);

      clear(svgM);
      svgM.setAttribute("viewBox", `0 0 ${W} ${H}`);
      const hatch = addHatchDef(svgM, "hatch-lab2");
      const clip = addClip(svgM, "clip-lab2", pad, pw, ph);
      drawFrame(svgM, pad, pw, ph, { fill: hatch });

      let cmapFn = cmapInferno86;
      let valToFrac;
      let cbTicks;
      let cbTitle;
      if (currentObs === "d_cont") {
        cmapFn = cmapInferno86;
        valToFrac = (v) => Math.log10(Math.max(1, v)) / Math.log10(128);
        cbTicks = [[0, "1"], [Math.log10(4) / Math.log10(128), "4"], [Math.log10(16) / Math.log10(128), "16"], [Math.log10(64) / Math.log10(128), "64"]];
        cbTitle = [["⟨", "r"], ["d", "i"], ["cont", "sub"], [" | ", "r"], ["k", "i"], [" > 0⟩", "r"]];
      } else if (currentObs === "k") {
        cmapFn = cmapViridis;
        valToFrac = (v) => {
          if (v <= 0) return 0;
          const lin = 1 / 256;
          if (v <= lin) return 0.17 * (v / lin);
          return 0.17 + 0.83 * ((Math.log10(v) - Math.log10(lin)) / -Math.log10(lin));
        };
        cbTicks = [
          [0, "0"],
          [0.17, [["1/", "r"], ["n", "i"]]],
          [0.17 + 0.83 * ((Math.log10(0.01) - Math.log10(1 / 256)) / -Math.log10(1 / 256)), [["10", "r"], ["−2", "sup"]]],
          [0.17 + 0.83 * ((Math.log10(0.1) - Math.log10(1 / 256)) / -Math.log10(1 / 256)), [["10", "r"], ["−1", "sup"]]],
          [1, "1"],
        ];
        cbTitle = [["⟨", "r"], ["k", "i"], ["⟩/", "r"], ["n", "i"]];
      } else {
        cmapFn = cmapCividis;
        valToFrac = (v) => (v <= 0 ? 0 : (Math.log10(Math.max(1e-3, v)) + 3) / 3);
        cbTicks = [
          [0, [["10", "r"], ["−3", "sup"]]],
          [1 / 3, [["10", "r"], ["−2", "sup"]]],
          [2 / 3, [["10", "r"], ["−1", "sup"]]],
          [1, "1"],
        ];
        cbTitle = [["Φ", "r"], ["n", "isub"]];
      }

      const g = el("g", { "clip-path": clip }, svgM);
      for (let i = 0; i < rates.length; i++) {
        const y0 = yOf(pEdges[i + 1]);
        const h = yOf(pEdges[i]) - y0;
        const row = mapData.rows[i];
        for (let j = 0; j < depths.length; j++) {
          const val = row[j];
          if (val === null || val === undefined) continue;
          const x0 = xOf(tEdges[j]);
          const w = xOf(tEdges[j + 1]) - x0;
          el("rect", {
            x: x0.toFixed(1),
            y: y0.toFixed(1),
            width: (w + 0.5).toFixed(1),
            height: (h + 0.5).toFixed(1),
            fill: cmapFn(valToFrac(val)),
          }, g);
        }
      }

      const showCurves = curvesChk && curvesChk.checked && currentBeta === "1" && currentObs === "d_cont";
      if (showCurves && labs.fig1c_curves) {
        const cRows = labs.fig1c_curves;
        const tau1Pts = [];
        if (labs.fig1c_tau1_edge && labs.fig1c_tau1_edge.T) {
          tau1Pts.push([labs.fig1c_tau1_edge.T, labs.fig1c_tau1_edge.p]);
        }
        for (const r of cRows) {
          if (Number.isFinite(r.tau1) && r.tau1 >= 1) tau1Pts.push([r.tau1, r.p]);
        }
        if (tau1Pts.length > 1) {
          const d = tau1Pts.map((pt, idx) => `${idx === 0 ? "M" : "L"} ${xOf(pt[0]).toFixed(1)} ${yOf(pt[1]).toFixed(1)}`).join(" ");
          el("path", { d, fill: "none", stroke: "#111111", "stroke-width": 3.0, "stroke-linecap": "round" }, g);
          el("path", { d, fill: "none", stroke: "#ffffff", "stroke-width": 1.6, "stroke-linecap": "round" }, g);
        }
        const tEncPts = cRows.filter((r) => Number.isFinite(r.T_c) && r.T_c >= 1);
        if (tEncPts.length > 1) {
          const d = tEncPts.map((r, idx) => `${idx === 0 ? "M" : "L"} ${xOf(r.T_c).toFixed(1)} ${yOf(r.p).toFixed(1)}`).join(" ");
          el("path", { d, fill: "none", stroke: "#111111", "stroke-width": 3.2, "stroke-linecap": "round" }, g);
          el("path", { d, fill: "none", stroke: CYAN, "stroke-width": 1.8, "stroke-linecap": "round" }, g);
        }
        if (labs.fig1c_pc && labs.fig1c_pc.p_c) {
          const yp = yOf(labs.fig1c_pc.p_c);
          el("line", { x1: pad.l, y1: yp, x2: pad.l + pw, y2: yp, stroke: "#3a1630", "stroke-width": 2.1, "stroke-dasharray": "6 2 1.5 2" }, g);
          el("line", { x1: pad.l, y1: yp, x2: pad.l + pw, y2: yp, stroke: MAGENTA, "stroke-width": 1.3, "stroke-dasharray": "6 2 1.5 2" }, g);
        }
      }

      if (currentP >= pMin && currentP <= pMax) {
        const py = yOf(currentP);
        el("line", { x1: pad.l, y1: py, x2: pad.l + pw, y2: py, stroke: "rgba(255,255,255,0.85)", "stroke-width": 1.0, "stroke-dasharray": "3 3" }, g);
      }

      const hitRect = el("rect", { x: pad.l, y: pad.t, width: pw, height: ph, fill: "transparent", style: "cursor:crosshair" }, svgM);
      hitRect.addEventListener("mousemove", (ev) => {
        const bb = hitRect.getBoundingClientRect();
        const fx = (ev.clientX - bb.left) / bb.width;
        const fy = 1 - (ev.clientY - bb.top) / bb.height;
        const tHover = Math.pow(tMax, Math.max(0, Math.min(1, fx)));
        const pHover = pMin * Math.pow(pMax / pMin, Math.max(0, Math.min(1, fy)));
        let ri = 0;
        for (let i = 1; i < rates.length; i++) if (Math.abs(rates[i] - pHover) < Math.abs(rates[ri] - pHover)) ri = i;
        let tj = 0;
        for (let j = 1; j < depths.length; j++) if (Math.abs(Math.log(depths[j]) - Math.log(tHover)) < Math.abs(Math.log(depths[tj]) - Math.log(tHover))) tj = j;
        const v = mapData.rows[ri][tj];
        const aliveStr = currentBeta === "1" && currentObs === "d_cont" && aliveLookup.has(`${rates[ri].toFixed(2)}_${depths[tj]}`)
          ? ` \\cdot \\text{alive} = ${(100 * aliveLookup.get(`${rates[ri].toFixed(2)}_${depths[tj]}`)).toFixed(1)}\\%`
          : "";
        if (v === null || v === undefined) {
          setMathHtml(readout, `\\(\\beta = ${currentBeta},\\; p = ${rates[ri].toFixed(2)},\\; T = ${depths[tj]}\\) &middot; purified (&lt; 10% holding a code)`);
        } else {
          const valTex =
            currentObs === "d_cont"
              ? `\\langle d_{\\mathrm{cont}} \\mid k > 0 \\rangle = ${v.toFixed(2)}`
              : currentObs === "k"
              ? `\\langle k \\rangle / n = ${v.toFixed(4)}`
              : `\\Phi_n = ${v.toFixed(4)}`;
          setMathHtml(readout, `\\(\\beta = ${currentBeta},\\; p = ${rates[ri].toFixed(2)},\\; T = ${depths[tj]} \\cdot ${valTex}${aliveStr}\\)`);
        }
      });

      drawFrame(svgM, pad, pw, ph, { fill: "none" });
      const xTicks = logTicksBetween(1, tMax, xOf, (_b, e) => e >= 0 && e <= 3);
      const yTicks = [0.1, 0.2, 0.5].map((p) => ({ pos: yOf(p), minor: false, label: String(p) }));
      for (const p of [0.05, 0.06, 0.07, 0.08, 0.09, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9]) {
        yTicks.push({ pos: yOf(p), minor: true });
      }
      drawInwardTicks(svgM, pad, pw, ph, xTicks, yTicks);
      drawColorbar(svgM, pad.l + pw + 7, pad.t, 9, ph, cmapFn, cbTicks, cbTitle);

      const nTag = isPhi ? "2048" : "256";
      svgMath(svgM, pad.l, pad.t - 8, [["n", "i"], [` = ${nTag}, `, "r"], ["β", "i"], [` = ${currentBeta}`, "r"]], { "font-size": 9.2 });
      svgMath(svgM, pad.l + pw / 2, H - 6, [["depth ", "r"], ["T", "i"], [" (layers)", "r"]], { "text-anchor": "middle", "font-size": 10 });
      const yl = svgMath(svgM, 13, pad.t + ph / 2, [["measurement rate ", "r"], ["p", "i"]], { "text-anchor": "middle", "font-size": 10 });
      yl.setAttribute("transform", `rotate(-90 13 ${pad.t + ph / 2})`);
    }

    betaBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        currentBeta = btn.dataset.lab2Beta;
        toggleGroupActive(betaBtns, (b) => b.dataset.lab2Beta === currentBeta);
        if (curvesChk) curvesChk.disabled = !(currentBeta === "1" && currentObs === "d_cont");
        renderCircuit();
        renderMap();
      });
    });
    obsBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        currentObs = btn.dataset.lab2Obs;
        toggleGroupActive(obsBtns, (b) => b.dataset.lab2Obs === currentObs);
        if (curvesChk) curvesChk.disabled = !(currentBeta === "1" && currentObs === "d_cont");
        renderMap();
      });
    });
    if (curvesChk) curvesChk.addEventListener("change", renderMap);
    if (pSlider) {
      pSlider.addEventListener("input", () => {
        currentP = parseFloat(pSlider.value);
        setMathHtml(pVal, `\\(p = ${currentP.toFixed(2)}\\)`);
        renderCircuit();
        renderMap();
      });
    }
    toggleGroupActive(betaBtns, (b) => b.dataset.lab2Beta === currentBeta);
    toggleGroupActive(obsBtns, (b) => b.dataset.lab2Obs === currentObs);
    renderCircuit();
    renderMap();
  }

  // ---- Lab 3: Fig. 2(a), Fig. 2(b), and Fig. 2(c) ----
  function initLab3(labs) {
    const svgRD = document.getElementById("lab3-rd-svg");
    const svgB = document.getElementById("lab3-svg");
    const svgD = document.getElementById("lab3-d-svg");
    const dReadout = document.getElementById("lab3-d-readout");
    const slider = document.getElementById("lab3-arc");
    const valEl = document.getElementById("lab3-arc-val");
    const statsEl = document.getElementById("lab3-stats");
    const btnMain = document.getElementById("lab3-rd-main");
    const btnInset = document.getElementById("lab3-rd-inset");
    const jBtns = document.querySelectorAll("[data-lab3-j]");
    const bBtns = document.querySelectorAll("[data-lab3-b]");
    const nBtns = Array.from(document.querySelectorAll("[data-lab3-n]")).map((b) => {
      b.dataset.val = b.dataset.lab3N;
      return b;
    });
    if (!svgB || !labs.fig2b) return;

    let rdInset = false;
    let selectedJ = "all";
    let selectedB = "both";
    let activeSizes2B = new Set(SIZES_2B);
    let currentArc = slider ? parseFloat(slider.value) : 0.15;

    function interp(pts, x) {
      if (!pts || !pts.length) return NaN;
      if (x <= pts[0][0]) return pts[0][1];
      for (let i = 1; i < pts.length; i++) {
        if (x <= pts[i][0]) {
          const t = (x - pts[i - 1][0]) / (pts[i][0] - pts[i - 1][0]);
          return pts[i - 1][1] + t * (pts[i][1] - pts[i - 1][1]);
        }
      }
      return pts[pts.length - 1][1];
    }

    function renderRD() {
      if (!svgRD || !labs.fig2a_main) return;
      const W = 380;
      const H = 266;
      const pad = { l: 50, r: 16, t: 22, b: 36 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;
      const xOf = (r) => pad.l + r * pw;
      const yOf = (d) => pad.t + ph - (d / 0.16) * ph;

      clear(svgRD);
      svgRD.setAttribute("viewBox", `0 0 ${W} ${H}`);
      drawFrame(svgRD, pad, pw, ph);
      const clip = addClip(svgRD, "clip-2a", pad, pw, ph);
      const g = el("g", { "clip-path": clip }, svgRD);

      if (!rdInset) {
        const halfPts = [];
        for (const j of ANGLES_7) {
          const pts = (labs.fig2a_main[j] || []).slice().sort((a, b) => a[1] - b[1]);
          if (!pts.length) continue;
          const emph = selectedJ === "all" || selectedJ === j;
          const col = labs.fig2_colors[j] || ANGLE_COLORS[j];
          const op = emph ? 1 : 0.16;
          el("path", {
            d: pts.map((p, i) => `${i === 0 ? "M" : "L"} ${xOf(p[1]).toFixed(1)} ${yOf(p[2]).toFixed(1)}`).join(" "),
            fill: "none",
            stroke: col,
            "stroke-width": emph && selectedJ !== "all" ? 2.0 : 1.3,
            opacity: op,
          }, g);
          for (const p of pts) {
            if (p[3] > 0 && emph) {
              el("line", {
                x1: xOf(p[1]),
                y1: yOf(p[2] - p[3]),
                x2: xOf(p[1]),
                y2: yOf(p[2] + p[3]),
                stroke: col,
                "stroke-width": 0.7,
                opacity: 0.75,
              }, g);
            }
            if (p[4] === 1) halfPts.push([p[1], p[2], j]);
          }
        }
        if (halfPts.length > 1) {
          el("path", {
            d: halfPts.map((p, i) => `${i === 0 ? "M" : "L"} ${xOf(p[0]).toFixed(1)} ${yOf(p[1]).toFixed(1)}`).join(" "),
            fill: "none",
            stroke: "#444444",
            "stroke-width": 0.9,
            "stroke-dasharray": "3 2.5",
          }, g);
        }
        for (const [r, d, j] of halfPts) {
          el("circle", {
            cx: xOf(r),
            cy: yOf(d),
            r: 4.1,
            fill: "none",
            stroke: "#111111",
            "stroke-width": 1.1,
            opacity: selectedJ === "all" || selectedJ === j ? 1 : 0.2,
          }, g);
        }
      } else {
        for (const j of ["0", "49"]) {
          const base = j === "0" ? BETA0 : BETA1;
          for (let si = 0; si < SIZES_2B.length; si++) {
            const n = SIZES_2B[si];
            if (!activeSizes2B.has(n)) continue;
            const pts = (labs.fig2a_inset[`j${j}_n${n}`] || []).slice().sort((a, b) => a[1] - b[1]);
            if (!pts.length) continue;
            const col = lerpHex(tintWhite(base, 0.35), base, si / (SIZES_2B.length - 1));
            el("path", {
              d: pts.map((p, i) => `${i === 0 ? "M" : "L"} ${xOf(p[1]).toFixed(1)} ${yOf(p[2]).toFixed(1)}`).join(" "),
              fill: "none",
              stroke: col,
              "stroke-width": 1.25,
              opacity: 0.88,
            }, g);
          }
        }
      }

      const xTicks = [0, 0.25, 0.5, 0.75, 1].map((v) => ({ pos: xOf(v), minor: false, label: String(v) }));
      const yTicks = [0, 0.05, 0.1, 0.15].map((v) => ({ pos: yOf(v), minor: false, label: v.toFixed(2) }));
      drawInwardTicks(svgRD, pad, pw, ph, xTicks, yTicks);
      if (rdInset) {
        svgMath(svgRD, pad.l, pad.t - 6, [["n", "i"], [" = 96–256, ", "r"], ["β", "i"], [" = 0 and 1", "r"]], { "font-size": 9.1 });
      } else {
        svgMath(svgRD, pad.l, pad.t - 6, [["n", "i"], [" = 256, ", "r"], ["T", "i"], [" = 8 log", "r"], ["2", "sub"], ["n", "i"]], { "font-size": 9.1 });
      }
      svgMath(svgRD, pad.l + pw / 2, H - 6, [["rate ⟨", "r"], ["k", "i"], [" | ", "r"], ["k", "i"], [" > 0⟩/", "r"], ["n", "i"]], { "text-anchor": "middle", "font-size": 10 });
      const yl = svgMath(svgRD, 13, pad.t + ph / 2, [["⟨", "r"], ["d", "i"], ["cont", "sub"], [" | ", "r"], ["k", "i"], [" > 0⟩/", "r"], ["n", "i"]], { "text-anchor": "middle", "font-size": 10 });
      yl.setAttribute("transform", `rotate(-90 13 ${pad.t + ph / 2})`);
    }

    function renderB() {
      const W = 380;
      const H = 266;
      const pad = { l: 48, r: 16, t: 22, b: 36 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;
      const xOf = (a) => pad.l + (a / 0.5) * pw;
      const yOf = (y) => pad.t + ph - ((y + 0.03) / 0.55) * ph;

      clear(svgB);
      svgB.setAttribute("viewBox", `0 0 ${W} ${H}`);
      drawFrame(svgB, pad, pw, ph);
      const clip = addClip(svgB, "clip-2b", pad, pw, ph);
      const g = el("g", { "clip-path": clip }, svgB);

      const betas = selectedB === "both" ? [0, 1] : [Number(selectedB)];
      for (const b of betas) {
        const base = b === 0 ? BETA0 : BETA1;
        for (let si = 0; si < SIZES_2B.length; si++) {
          const n = SIZES_2B[si];
          if (!activeSizes2B.has(n)) continue;
          const pts = labs.fig2b.curves[`b${b}_n${n}`];
          if (!pts) continue;
          const col = lerpHex(tintWhite(base, 0.30), base, si / (SIZES_2B.length - 1));
          el("path", {
            d: pts.map((p, i) => `${i === 0 ? "M" : "L"} ${xOf(p[0]).toFixed(1)} ${yOf(p[1]).toFixed(1)}`).join(" "),
            fill: "none",
            stroke: col,
            "stroke-width": 1.35,
          }, g);
        }
      }

      for (const o of labs.fig2b.onsets) {
        if (selectedB !== "both" && o.beta !== Number(selectedB)) continue;
        if (!activeSizes2B.has(o.n)) continue;
        el("line", {
          x1: xOf(o.Astar_over_n),
          y1: yOf(-0.028),
          x2: xOf(o.Astar_over_n),
          y2: yOf(-0.002),
          stroke: o.color,
          "stroke-width": 1.5,
        }, g);
      }

      const cx = xOf(currentArc);
      el("line", { x1: cx, y1: pad.t, x2: cx, y2: pad.t + ph, stroke: "#6b7280", "stroke-width": 0.9, "stroke-dasharray": "3 3" }, g);

      const xTicks = [0, 0.1, 0.2, 0.3, 0.4, 0.5].map((v) => ({ pos: xOf(v), minor: false, label: v.toFixed(1) }));
      const yTicks = [0, 0.1, 0.2, 0.3, 0.4, 0.5].map((v) => ({ pos: yOf(v), minor: false, label: v.toFixed(1) }));
      drawInwardTicks(svgB, pad, pw, ph, xTicks, yTicks);
      svgMath(svgB, pad.l, pad.t - 6, [["p", "i"], [" ≃ ", "r"], ["p", "i"], ["c", "isub"], ["/2, ", "r"], ["n", "i"], [" = 96–256", "r"]], { "font-size": 9.1 });
      svgMath(svgB, pad.l + pw / 2, H - 6, [["|", "r"], ["A", "i"], ["|/", "r"], ["n", "i"]], { "text-anchor": "middle", "font-size": 10.2 });
      const yl = svgMath(svgB, 13, pad.t + ph / 2, [["⟨", "r"], ["I", "i"], ["(", "r"], ["A", "i"], [":", "r"], ["R", "i"], [")/2", "r"], ["k", "i"], [" | ", "r"], ["k", "i"], [" > 0⟩", "r"]], { "text-anchor": "middle", "font-size": 9.8 });
      yl.setAttribute("transform", `rotate(-90 13 ${pad.t + ph / 2})`);

      const maxN = Math.max(...Array.from(activeSizes2B));
      const v0 = interp(labs.fig2b.curves[`b0_n${maxN}`], currentArc);
      const v1 = interp(labs.fig2b.curves[`b1_n${maxN}`], currentArc);
      const o0 = labs.fig2b.onsets.find((o) => o.beta === 0 && o.n === maxN);
      const o1 = labs.fig2b.onsets.find((o) => o.beta === 1 && o.n === maxN);
      setMathHtml(valEl, `\\(|A|/n = ${currentArc.toFixed(2)}\\)`);
      setMathHtml(
        statsEl,
        [
          `<span class="stat-chip">\\(n = ${maxN}\\)</span>`,
          `<span class="stat-chip">\\(\\beta = 0\\): <strong>${v0.toFixed(4)}</strong> (\\(A^*/n = ${o0 ? o0.Astar_over_n.toFixed(3) : "\\text{---}"}\\))</span>`,
          `<span class="stat-chip">\\(\\beta = 1\\): <strong>${v1.toFixed(4)}</strong> (\\(A^*/n = ${o1 ? o1.Astar_over_n.toFixed(3) : "\\text{---}"}\\))</span>`,
        ].join("")
      );
    }

    function renderD() {
      if (!svgD || !labs.fig2c_D) return;
      const W = 400;
      const H = 266;
      const pad = { l: 50, r: 16, t: 24, b: 36 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;
      const xOf = (n) => pad.l + ((Math.log10(n) - Math.log10(52)) / (Math.log10(40000) - Math.log10(52))) * pw;
      const yOf = (d) => pad.t + ph - ((d + 4.8) / (2.5 + 4.8)) * ph;

      clear(svgD);
      svgD.setAttribute("viewBox", `0 0 ${W} ${H}`);
      drawFrame(svgD, pad, pw, ph);
      const clip = addClip(svgD, "clip-2c", pad, pw, ph);
      const g = el("g", { "clip-path": clip }, svgD);

      el("line", { x1: pad.l, y1: yOf(0), x2: pad.l + pw, y2: yOf(0), stroke: "#555555", "stroke-width": 0.9, "stroke-dasharray": "4 3" }, g);

      for (const j of ANGLES_7) {
        const pts = labs.fig2c_D[j] || [];
        if (!pts.length) continue;
        const emph = selectedJ === "all" || selectedJ === j;
        const col = labs.fig2_colors[j] || ANGLE_COLORS[j];
        el("path", {
          d: pts.map((p, i) => `${i === 0 ? "M" : "L"} ${xOf(p[0]).toFixed(1)} ${yOf(p[1]).toFixed(1)}`).join(" "),
          fill: "none",
          stroke: col,
          "stroke-width": emph && selectedJ !== "all" ? 2.0 : 1.35,
          opacity: emph ? 1 : 0.16,
        }, g);
        for (const p of pts) {
          const c = el("circle", {
            cx: xOf(p[0]),
            cy: yOf(p[1]),
            r: emph ? 2.4 : 1.5,
            fill: col,
            opacity: emph ? 1 : 0.16,
            style: "cursor:pointer",
          }, g);
          if (dReadout) {
            c.addEventListener("mouseenter", () => {
              const bVal = Math.pow(Math.sin((Number(j) * Math.PI) / 98), 2);
              setMathHtml(dReadout, `\\(j = ${j}\\; (\\beta = ${bVal.toFixed(3)}),\\; n = ${p[0]} \\cdot \\mathcal{D} = ${(p[1] / 100).toFixed(5)} \\pm ${(p[2] / 100).toFixed(5)}\\)`);
            });
          }
        }
      }

      const xTicks = [100, 1000, 10000].map((n) => ({
        pos: xOf(n),
        minor: false,
        tokens: [["10", "r"], [String(Math.round(Math.log10(n))), "sup"]],
      }));
      for (const n of [60, 70, 80, 90, 200, 300, 400, 500, 600, 700, 800, 900, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 20000, 30000]) {
        xTicks.push({ pos: xOf(n), minor: true });
      }
      const yTicks = [-4, -2, 0, 2].map((v) => ({ pos: yOf(v), minor: false, label: String(v) }));
      drawInwardTicks(svgD, pad, pw, ph, xTicks, yTicks);
      svgMath(svgD, pad.l, pad.t - 6, [["×10", "r"], ["−2", "sup"]], { "font-size": 9.1 });
      svgMath(svgD, pad.l + pw / 2, H - 6, [["n", "i"]], { "text-anchor": "middle", "font-size": 10.2 });
      const yl = svgMath(svgD, 14, pad.t + ph / 2, [["𝒟", "r"], ["(", "r"], ["β", "i"], [", 0.1, ", "r"], ["n", "i"], [")", "r"]], { "text-anchor": "middle", "font-size": 10 });
      yl.setAttribute("transform", `rotate(-90 14 ${pad.t + ph / 2})`);
    }

    if (btnMain && btnInset) {
      btnMain.addEventListener("click", () => {
        rdInset = false;
        btnMain.classList.add("active");
        btnInset.classList.remove("active");
        renderRD();
      });
      btnInset.addEventListener("click", () => {
        rdInset = true;
        btnInset.classList.add("active");
        btnMain.classList.remove("active");
        renderRD();
      });
    }
    jBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        selectedJ = btn.dataset.lab3J;
        toggleGroupActive(jBtns, (b) => b.dataset.lab3J === selectedJ);
        renderRD();
        renderD();
      });
    });
    bBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        selectedB = btn.dataset.lab3B;
        toggleGroupActive(bBtns, (b) => b.dataset.lab3B === selectedB);
        renderB();
      });
    });
    bindSizeToggle(nBtns, SIZES_2B, (sel) => {
      activeSizes2B = sel;
      renderB();
      if (rdInset) renderRD();
    });
    if (slider) {
      slider.addEventListener("input", () => {
        currentArc = parseFloat(slider.value);
        renderB();
      });
    }
    toggleGroupActive(jBtns, (b) => b.dataset.lab3J === selectedJ);
    toggleGroupActive(bBtns, (b) => b.dataset.lab3B === selectedB);
    renderRD();
    renderB();
    renderD();
  }

  // ---- Lab 4: Exact Fig. 2(d) ----
  function initLab4(labs) {
    const svg = document.getElementById("lab4-svg");
    const slider = document.getElementById("lab4-e");
    const valEl = document.getElementById("lab4-e-val");
    const statsEl = document.getElementById("lab4-stats");
    const betaBtns = document.querySelectorAll("[data-lab4-beta]");
    const codeBtns = document.querySelectorAll("[data-lab4-codes]");
    if (!svg || !labs.fig2d) return;

    let selectedBeta = "both";
    let selectedCodes = "both";
    let logE = slider ? parseFloat(slider.value) : -2.0;

    function nearest(pts, eTarget) {
      if (!pts || !pts.length) return null;
      return pts.reduce((best, p) => (Math.abs(Math.log10(p[0]) - Math.log10(eTarget)) < Math.abs(Math.log10(best[0]) - Math.log10(eTarget)) ? p : best), pts[0]);
    }

    function render() {
      const eTarget = Math.pow(10, logE);
      const W = 500;
      const H = 316;
      const pad = { l: 58, r: 20, t: 22, b: 42 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;
      const eLo = 1e-4 / 1.4;
      const eHi = 0.3 * 1.4;
      const pLo = Math.pow(10, -8.8);
      const pHi = 4.0;
      const xOf = (e) => pad.l + ((Math.log10(e) - Math.log10(eLo)) / (Math.log10(eHi) - Math.log10(eLo))) * pw;
      const yOf = (p) => pad.t + ph - ((Math.log10(Math.max(pLo, p)) - Math.log10(pLo)) / (Math.log10(pHi) - Math.log10(pLo))) * ph;

      clear(svg);
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      drawFrame(svg, pad, pw, ph);
      const clip = addClip(svg, "clip-2d", pad, pw, ph);
      const g = el("g", { "clip-path": clip }, svg);

      for (const gd of labs.fig2d.guides || []) {
        el("line", {
          x1: xOf(gd.e_start),
          y1: yOf(gd.P_start),
          x2: xOf(gd.e_end),
          y2: yOf(gd.P_end),
          stroke: INK,
          "stroke-width": 1.0,
        }, g);
        const toks = gd.slope === 1 ? [["∝ ", "r"], ["e", "i"]] : [["∝ ", "r"], ["e", "i"], ["2", "sup"]];
        svgMath(g, xOf(gd.e_end) - 2, yOf(gd.P_end) - 4, toks, { "text-anchor": "end", "font-size": 9.8 });
      }

      const hitB1 = nearest(labs.fig2d.points.b1_all, eTarget);
      const eShown = hitB1 ? hitB1[0] : eTarget;
      el("line", {
        x1: xOf(eShown),
        y1: pad.t,
        x2: xOf(eShown),
        y2: pad.t + ph,
        stroke: "#9ca3af",
        "stroke-width": 0.9,
        "stroke-dasharray": "3 3",
      }, g);

      const betas = selectedBeta === "both" ? [0, 1] : [Number(selectedBeta)];
      const codeSets = selectedCodes === "both" ? ["all", "d2"] : [selectedCodes];

      for (const b of betas) {
        const col = b === 0 ? BETA0 : BETA1;
        for (const codes of codeSets) {
          const pts = (labs.fig2d.points[`b${b}_${codes}`] || []).filter((p) => p[1] > 0);
          const isFilled = codes === "all";
          for (const [e, pf, se] of pts) {
            const lo = Math.max(pLo, pf - se);
            const hi = Math.min(pHi, pf + se);
            el("line", { x1: xOf(e), y1: yOf(lo), x2: xOf(e), y2: yOf(hi), stroke: col, "stroke-width": 0.9 }, g);
            const isSel = Math.abs(Math.log10(e) - Math.log10(eShown)) < 0.03;
            const r = isSel ? 4.8 : 3.4;
            if (b === 0) {
              el("circle", { cx: xOf(e), cy: yOf(pf), r, fill: isFilled ? col : "#ffffff", stroke: col, "stroke-width": 1.2 }, g);
            } else {
              el("rect", { x: xOf(e) - r + 0.3, y: yOf(pf) - r + 0.3, width: (r - 0.3) * 2, height: (r - 0.3) * 2, fill: isFilled ? col : "#ffffff", stroke: col, "stroke-width": 1.2 }, g);
            }
          }
        }
      }

      const ix = pad.l + pw - 146;
      const iy = pad.t + ph - 68;
      svgMath(svg, ix + 132, iy + 8, [["codes with ", "r"], ["d", "i"], [" ≥ 2", "r"]], { "text-anchor": "end", "font-size": 9.3 });
      (labs.fig2d.shares || []).forEach((sh, idx) => {
        const by = iy + 27 + idx * 24;
        const bw = 132;
        const col = sh.beta === 0 ? BETA0 : BETA1;
        svgMath(svg, ix, by - 5, [["β", "i"], [` = ${sh.beta}`, "r"]], { "font-size": 9.0 });
        svgText(svg, ix + bw, by - 5, `${(sh.share * 100).toFixed(1)}%`, { "text-anchor": "end", "font-size": 9.0 });
        el("rect", { x: ix, y: by, width: bw, height: 6.5, fill: "#e0e0e0" }, svg);
        el("rect", { x: ix, y: by, width: bw * sh.share, height: 6.5, fill: col }, svg);
        const lo = Math.max(0, sh.share - sh.share_se);
        const hi = Math.min(1, sh.share + sh.share_se);
        el("line", { x1: ix + bw * lo, y1: by + 3.25, x2: ix + bw * hi, y2: by + 3.25, stroke: INK, "stroke-width": 0.9 }, svg);
        el("line", { x1: ix + bw * lo, y1: by + 1.0, x2: ix + bw * lo, y2: by + 5.5, stroke: INK, "stroke-width": 0.9 }, svg);
        el("line", { x1: ix + bw * hi, y1: by + 1.0, x2: ix + bw * hi, y2: by + 5.5, stroke: INK, "stroke-width": 0.9 }, svg);
      });

      const xTicks = logTicksBetween(eLo, eHi, xOf);
      const yTicks = logTicksBetween(pLo, pHi, yOf, (_b, e) => e % 2 === 0);
      drawInwardTicks(svg, pad, pw, ph, xTicks, yTicks);
      svgMath(svg, pad.l + 8, pad.t + 16, [["n", "i"], [" = 256, ", "r"], ["p", "i"], [" ≃ ", "r"], ["p", "i"], ["c", "isub"], ["/2", "r"]], { "font-size": 9.5 });
      svgMath(svg, pad.l + pw / 2, H - 8, [["erasure probability ", "r"], ["e", "i"]], { "text-anchor": "middle", "font-size": 10.3 });
      const yl = svgMath(svg, 15, pad.t + ph / 2, [["⟨", "r"], ["P", "i"], ["f", "isub"], ["(", "r"], ["e", "i"], [")⟩", "r"]], { "text-anchor": "middle", "font-size": 10.3 });
      yl.setAttribute("transform", `rotate(-90 15 ${pad.t + ph / 2})`);

      el("circle", { cx: pad.l + 112, cy: pad.t - 10, r: 3.1, fill: BETA0 }, svg);
      el("rect", { x: pad.l + 119, y: pad.t - 13, width: 6.2, height: 6.2, fill: BETA1 }, svg);
      svgText(svg, pad.l + 130, pad.t - 6.8, "all codes", { "font-size": 9.2 });
      el("circle", { cx: pad.l + 190, cy: pad.t - 10, r: 3.1, fill: "#ffffff", stroke: BETA0, "stroke-width": 1.1 }, svg);
      el("rect", { x: pad.l + 197, y: pad.t - 13, width: 6.2, height: 6.2, fill: "#ffffff", stroke: BETA1, "stroke-width": 1.1 }, svg);
      svgMath(svg, pad.l + 208, pad.t - 6.8, [["d", "i"], [" ≥ 2", "r"]], { "font-size": 9.2 });

      const b0a = nearest(labs.fig2d.points.b0_all, eShown);
      const b0d = nearest(labs.fig2d.points.b0_d2, eShown);
      const b1a = nearest(labs.fig2d.points.b1_all, eShown);
      const b1d = nearest(labs.fig2d.points.b1_d2, eShown);
      const ratio = b1a && b1d && b1d[1] > 0 ? b1a[1] / b1d[1] : NaN;
      setMathHtml(valEl, `\\(e \\approx ${fmtSciLatex(eShown)}\\)`);
      setMathHtml(
        statsEl,
        [
          `<span class="stat-chip">\\(\\beta = 0\\) (all / \\(d \\ge 2\\)): <strong>\\(${b0a ? fmtSciLatex(b0a[1]) : "\\text{---}"}\\) / \\(${b0d ? fmtSciLatex(b0d[1]) : "\\text{---}"}\\)</strong></span>`,
          `<span class="stat-chip">\\(\\beta = 1\\) (all / \\(d \\ge 2\\)): <strong>\\(${b1a ? fmtSciLatex(b1a[1]) : "\\text{---}"}\\) / \\(${b1d ? fmtSciLatex(b1d[1]) : "\\text{---}"}\\)</strong></span>`,
          `<span class="stat-chip">\\(\\beta = 1\\) factor: <strong>${Number.isFinite(ratio) ? `\\(${ratio.toFixed(0)}\\times\\)` : "\\(\\text{---}\\)"}</strong></span>`,
        ].join("")
      );
    }

    betaBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        selectedBeta = btn.dataset.lab4Beta;
        toggleGroupActive(betaBtns, (b) => b.dataset.lab4Beta === selectedBeta);
        render();
      });
    });
    codeBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        selectedCodes = btn.dataset.lab4Codes;
        toggleGroupActive(codeBtns, (b) => b.dataset.lab4Codes === selectedCodes);
        render();
      });
    });
    if (slider) {
      slider.addEventListener("input", () => {
        logE = parseFloat(slider.value);
        render();
      });
    }
    toggleGroupActive(betaBtns, (b) => b.dataset.lab4Beta === selectedBeta);
    toggleGroupActive(codeBtns, (b) => b.dataset.lab4Codes === selectedCodes);
    render();
  }

  // ---- Lab 5: Fig. 3(a-d) + Fig. S7(a,b) ----
  function initLab5(labs) {
    const svgFront = document.getElementById("lab5-front-svg");
    const svg3c = document.getElementById("lab5-3c-svg");
    const r3c = document.getElementById("lab5-3c-readout");
    const svgScale = document.getElementById("lab5-scale-svg");
    const svgS7 = document.getElementById("lab5-s7-svg");
    const btnRaw = document.getElementById("lab5-raw");
    const btnCol = document.getElementById("lab5-collapse");
    const btnVar = document.getElementById("lab5-var");
    const btnS7b = document.getElementById("lab5-s7b");
    const btnS7a = document.getElementById("lab5-s7a");
    const betaBtns = document.querySelectorAll("[data-lab5-beta]");
    const nBtns = Array.from(document.querySelectorAll("[data-lab5-n]")).map((b) => {
      b.dataset.val = b.dataset.lab5N;
      return b;
    });
    const fitsChk = document.getElementById("lab5-fits");
    if (!svgFront || !labs.fig3a) return;

    let frontMode = "raw";
    let s7Mode = "b";
    let selectedBeta = "both";
    let activeSizes = new Set(SIZES_3);

    function renderFront() {
      const W = 384;
      const H = 266;
      const pad = { l: 48, r: 16, t: 20, b: 36 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;

      clear(svgFront);
      svgFront.setAttribute("viewBox", `0 0 ${W} ${H}`);
      drawFrame(svgFront, pad, pw, ph);
      const clip = addClip(svgFront, "clip-3ab", pad, pw, ph);
      const g = el("g", { "clip-path": clip }, svgFront);

      const xOf = (v) =>
        frontMode === "raw"
          ? pad.l + ((Math.log10(v) - Math.log10(4)) / (Math.log10(1000) - Math.log10(4))) * pw
          : pad.l + ((v + 2.5) / 6.0) * pw;
      const yMax = frontMode === "var" ? 0.28 : 1.03;
      const yOf = (p) => pad.t + ph - ((p + (frontMode === "var" ? 0 : 0.03)) / (yMax + (frontMode === "var" ? 0 : 0.03))) * ph;

      if (frontMode === "raw") {
        el("line", { x1: pad.l, y1: yOf(0.5), x2: pad.l + pw, y2: yOf(0.5), stroke: "#666666", "stroke-width": 0.9, "stroke-dasharray": "3 3" }, g);
      } else {
        el("line", { x1: xOf(0), y1: pad.t, x2: xOf(0), y2: pad.t + ph, stroke: "#666666", "stroke-width": 0.9, "stroke-dasharray": "3 3" }, g);
      }

      const betas = selectedBeta === "both" ? [0, 1] : [Number(selectedBeta)];
      for (const b of betas) {
        const ramp = b === 0 ? ["#bcd7f6", BETA0] : ["#facace", BETA1];
        for (let si = 0; si < SIZES_3.length; si++) {
          const n = SIZES_3[si];
          if (!activeSizes.has(n)) continue;
          const col = lerpHex(ramp[0], ramp[1], si / (SIZES_3.length - 1));
          const pts =
            frontMode === "raw"
              ? (labs.fig3a[`b${b}_n${n}`] || []).filter((p) => p[0] >= 4 && p[0] <= 1000)
              : (labs.fig3b[`b${b}_n${n}`] || []).filter((p) => p[0] >= -2.5 && p[0] <= 3.5);
          if (!pts.length) continue;
          const d = pts
            .map((p, i) => {
              const yv = frontMode === "var" ? p[1] * (1 - p[1]) : p[1];
              return `${i === 0 ? "M" : "L"} ${xOf(p[0]).toFixed(1)} ${yOf(yv).toFixed(1)}`;
            })
            .join(" ");
          el("path", { d, fill: "none", stroke: col, "stroke-width": 1.6 }, g);
        }
      }

      const xTicks =
        frontMode === "raw"
          ? logTicksBetween(4, 1000, xOf, (b) => b === 10 || b === 100 || b === 1000)
          : [-2, 0, 2].map((u) => ({ pos: xOf(u), minor: false, label: String(u) }));
      const yTicks =
        frontMode === "var"
          ? [0, 0.25].map((y) => ({ pos: yOf(y), minor: false, label: y.toFixed(2) }))
          : [0, 0.5, 1].map((y) => ({ pos: yOf(y), minor: false, label: String(y) }));
      drawInwardTicks(svgFront, pad, pw, ph, xTicks, yTicks);
      svgMath(svgFront, pad.l + 6, pad.t + 14, [["p", "i"], [" ≃ ", "r"], ["p", "i"], ["c", "isub"], ["/2", "r"]], { "font-size": 9.1 });
      if (frontMode === "raw") {
        svgMath(svgFront, pad.l + pw / 2, H - 6, [["depth ", "r"], ["T", "i"], [" (layers)", "r"]], { "text-anchor": "middle", "font-size": 10 });
      } else {
        svgMath(svgFront, pad.l + pw / 2, H - 6, [["u", "i"], [" = (", "r"], ["T", "i"], [" − ", "r"], ["T", "i"], ["enc", "sub"], [")/", "r"], ["w", "i"]], { "text-anchor": "middle", "font-size": 10 });
      }
      const yTok =
        frontMode === "var"
          ? [["Φ", "r"], ["n", "isub"], ["(1 − Φ", "r"], ["n", "isub"], [")", "r"]]
          : [["Φ", "r"], ["n", "isub"]];
      const yl = svgMath(svgFront, 14, pad.t + ph / 2, yTok, { "text-anchor": "middle", "font-size": 10 });
      yl.setAttribute("transform", `rotate(-90 14 ${pad.t + ph / 2})`);
    }

    function render3c() {
      if (!svg3c || !labs.fig3c_map || !labs.fig3c_fronts) return;
      const md = labs.fig3c_map;
      const rates = md.rates;
      const depths = md.depths;
      const tEdges = geomEdges(depths, 4, 1000);
      const pEdges = geomEdges(rates, 0.0475, 0.9525);
      const W = 384;
      const H = 266;
      const pad = { l: 48, r: 58, t: 22, b: 36 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;
      const xOf = (t) => pad.l + ((Math.log10(t) - Math.log10(4)) / (Math.log10(1000) - Math.log10(4))) * pw;
      const yOf = (p) => pad.t + ph - ((Math.log10(p) - Math.log10(0.0475)) / (Math.log10(0.9525) - Math.log10(0.0475))) * ph;

      clear(svg3c);
      svg3c.setAttribute("viewBox", `0 0 ${W} ${H}`);
      const hatch = addHatchDef(svg3c, "hatch-3c");
      const clip = addClip(svg3c, "clip-3c", pad, pw, ph);
      drawFrame(svg3c, pad, pw, ph, { fill: hatch });
      const g = el("g", { "clip-path": clip }, svg3c);

      const N = 2048;
      const loLog = Math.log10(1 / N);
      for (let i = 0; i < rates.length; i++) {
        const y0 = yOf(pEdges[i + 1]);
        const h = yOf(pEdges[i]) - y0;
        const row = md.rows[i];
        for (let j = 0; j < depths.length; j++) {
          const val = row[j];
          if (val === null || val === undefined) continue;
          const x0 = xOf(tEdges[j]);
          const w = xOf(tEdges[j + 1]) - x0;
          const fill = val < 1 / N ? BELOW_MAP : cmapYlOrBr((Math.log10(val) - loLog) / -loLog);
          el("rect", { x: x0.toFixed(1), y: y0.toFixed(1), width: (w + 0.5).toFixed(1), height: (h + 0.5).toFixed(1), fill }, g);
        }
      }

      el("line", { x1: pad.l, y1: yOf(0.1779), x2: pad.l + pw, y2: yOf(0.1779), stroke: "#ffffff", "stroke-width": 2.2, "stroke-dasharray": "4 2.5" }, g);
      el("line", { x1: pad.l, y1: yOf(0.1779), x2: pad.l + pw, y2: yOf(0.1779), stroke: MAGENTA, "stroke-width": 1.2, "stroke-dasharray": "4 2.5" }, g);

      for (const [key, col, dash] of [["T_enc", CYAN, ""], ["T_1n", INK, "4 2"]]) {
        const pts = labs.fig3c_fronts[key] || [];
        if (!pts.length) continue;
        const d = pts.map((pt, idx) => `${idx === 0 ? "M" : "L"} ${xOf(pt[1]).toFixed(1)} ${yOf(pt[0]).toFixed(1)}`).join(" ");
        el("path", { d, fill: "none", stroke: "#ffffff", "stroke-width": 2.6, "stroke-dasharray": dash }, g);
        el("path", { d, fill: "none", stroke: col, "stroke-width": 1.1, "stroke-dasharray": dash }, g);
        for (const [pv, tv, elo, ehi] of pts) {
          if (elo > 0 || ehi > 0) {
            el("line", { x1: xOf(Math.max(4, tv - elo)), y1: yOf(pv), x2: xOf(Math.min(1000, tv + ehi)), y2: yOf(pv), stroke: col, "stroke-width": 0.7 }, g);
          }
          if (key === "T_enc") {
            el("circle", { cx: xOf(tv), cy: yOf(pv), r: 2.2, fill: col, stroke: INK, "stroke-width": 0.45 }, g);
          } else {
            const x = xOf(tv);
            const y = yOf(pv);
            el("polygon", { points: `${x},${y - 2.6} ${x + 2.6},${y} ${x},${y + 2.6} ${x - 2.6},${y}`, fill: col }, g);
          }
        }
      }

      const hit = el("rect", { x: pad.l, y: pad.t, width: pw, height: ph, fill: "transparent", style: "cursor:crosshair" }, svg3c);
      if (r3c) {
        hit.addEventListener("mousemove", (ev) => {
          const bb = hit.getBoundingClientRect();
          const fx = (ev.clientX - bb.left) / bb.width;
          const fy = 1 - (ev.clientY - bb.top) / bb.height;
          const tH = 4 * Math.pow(250, Math.max(0, Math.min(1, fx)));
          const pH = 0.0475 * Math.pow(0.9525 / 0.0475, Math.max(0, Math.min(1, fy)));
          let ri = 0;
          for (let i = 1; i < rates.length; i++) if (Math.abs(rates[i] - pH) < Math.abs(rates[ri] - pH)) ri = i;
          let tj = 0;
          for (let j = 1; j < depths.length; j++) if (Math.abs(Math.log(depths[j]) - Math.log(tH)) < Math.abs(Math.log(depths[tj]) - Math.log(tH))) tj = j;
          const v = md.rows[ri][tj];
          if (v === null || v === undefined) {
            setMathHtml(r3c, `\\(p = ${rates[ri].toFixed(2)},\\; T = ${depths[tj]}\\) &middot; no code`);
          } else {
            setMathHtml(r3c, `\\(p = ${rates[ri].toFixed(2)},\\; T = ${depths[tj]} \\cdot \\langle \\ell \\mid k > 0 \\rangle / n = ${fmtSciLatex(v)}\\) (\\(\\langle \\ell \\rangle \\approx ${(v * N).toFixed(2)}\\))`);
          }
        });
      }

      drawFrame(svg3c, pad, pw, ph, { fill: "none" });
      const xTicks = logTicksBetween(4, 1000, xOf, (b) => b === 10 || b === 100 || b === 1000);
      const yTicks = [
        { pos: yOf(0.1), minor: false, label: "0.1" },
        { pos: yOf(0.1779), minor: false, label: "0.178", color: MAGENTA },
        { pos: yOf(0.5), minor: false, label: "0.5" },
      ];
      for (const p of [0.05, 0.06, 0.07, 0.08, 0.09, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9]) yTicks.push({ pos: yOf(p), minor: true });
      drawInwardTicks(svg3c, pad, pw, ph, xTicks, yTicks);
      drawColorbar(
        svg3c,
        pad.l + pw + 7,
        pad.t,
        9,
        ph,
        cmapYlOrBr,
        [
          [0, [["1/", "r"], ["n", "i"]]],
          [(-2 - loLog) / -loLog, [["10", "r"], ["−2", "sup"]]],
          [(-1 - loLog) / -loLog, [["10", "r"], ["−1", "sup"]]],
          [1, "1"],
        ],
        [["⟨", "r"], ["ℓ", "i"], [" | ", "r"], ["k", "i"], [" > 0⟩/", "r"], ["n", "i"]],
        { underColor: BELOW_MAP }
      );
      svgMath(svg3c, pad.l, pad.t - 6, [["n", "i"], [" = 2048, ", "r"], ["β", "i"], [" = 1", "r"]], { "font-size": 9.1 });
      svgMath(svg3c, pad.l + pw / 2, H - 6, [["depth ", "r"], ["T", "i"]], { "text-anchor": "middle", "font-size": 10 });
      const yl = svgMath(svg3c, 13, pad.t + ph / 2, [["measurement rate ", "r"], ["p", "i"]], { "text-anchor": "middle", "font-size": 10 });
      yl.setAttribute("transform", `rotate(-90 13 ${pad.t + ph / 2})`);
    }

    function renderScale() {
      if (!svgScale || !labs.fig3d_tc) return;
      const W = 384;
      const H = 266;
      const pad = { l: 50, r: 16, t: 20, b: 36 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;
      const xOf = (n) => pad.l + ((Math.log10(n) - Math.log10(48)) / (Math.log10(46000) - Math.log10(48))) * pw;
      const yOf = (t) => pad.t + ph - ((Math.log10(t) - Math.log10(11)) / (Math.log10(2500) - Math.log10(11))) * ph;

      clear(svgScale);
      svgScale.setAttribute("viewBox", `0 0 ${W} ${H}`);
      drawFrame(svgScale, pad, pw, ph);
      const clip = addClip(svgScale, "clip-3d", pad, pw, ph);
      const g = el("g", { "clip-path": clip }, svgScale);

      const betas = selectedBeta === "both" ? [0, 1] : [Number(selectedBeta)];
      for (const b of betas) {
        const col = b === 0 ? BETA0 : BETA1;
        if (fitsChk && fitsChk.checked) {
          const fit = (labs.fig3d_fits || []).find((f) => Number(f.beta) === b);
          if (fit) {
            const pathPts = [];
            for (let i = 0; i <= 60; i++) {
              const n = fit.n_from * Math.pow(fit.n_to / fit.n_from, i / 60);
              const t = b === 0 ? Math.exp(fit.intercept) * Math.pow(n, fit.slope) : fit.intercept + fit.slope * Math.log(n);
              pathPts.push(`${i === 0 ? "M" : "L"} ${xOf(n).toFixed(1)} ${yOf(t).toFixed(1)}`);
            }
            el("path", { d: pathPts.join(" "), fill: "none", stroke: col, "stroke-width": 1.4, "stroke-dasharray": b === 0 ? "4 2.5" : "" }, g);
          }
        }
        for (const r of labs.fig3d_tc.filter((row) => row[0] === b)) {
          const [, n, t, q16, q84, graphs] = r;
          el("line", { x1: xOf(n), y1: yOf(q16), x2: xOf(n), y2: yOf(q84), stroke: col, "stroke-width": 0.8 }, g);
          el("circle", { cx: xOf(n), cy: yOf(t), r: 3.1, fill: graphs >= 1000 ? col : "#ffffff", stroke: col, "stroke-width": 1.0 }, g);
        }
      }

      const xTicks = logTicksBetween(48, 46000, xOf);
      const yTicks = logTicksBetween(11, 2500, yOf);
      drawInwardTicks(svgScale, pad, pw, ph, xTicks, yTicks);
      svgMath(svgScale, pad.l + 6, pad.t + 14, [["p", "i"], [" ≃ ", "r"], ["p", "i"], ["c", "isub"], ["/2", "r"]], { "font-size": 9.1 });
      svgMath(svgScale, pad.l + pw / 2, H - 6, [["system size ", "r"], ["n", "i"]], { "text-anchor": "middle", "font-size": 10 });
      const yl = svgMath(svgScale, 14, pad.t + ph / 2, [["T", "i"], ["enc", "sub"], [" (layers)", "r"]], { "text-anchor": "middle", "font-size": 10 });
      yl.setAttribute("transform", `rotate(-90 14 ${pad.t + ph / 2})`);
    }

    function renderS7() {
      if (!svgS7) return;
      const W = 384;
      const H = 266;
      const pad = { l: 48, r: 16, t: 34, b: 36 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;

      clear(svgS7);
      svgS7.setAttribute("viewBox", `0 0 ${W} ${H}`);
      drawFrame(svgS7, pad, pw, ph);
      const clip = addClip(svgS7, "clip-s7", pad, pw, ph);
      const g = el("g", { "clip-path": clip }, svgS7);

      if (s7Mode === "b" && labs.figS7b) {
        const xOf = (th) => pad.l + (th / (Math.PI / 2)) * pw;
        const yOf = (y) => pad.t + ph - ((y + 0.04) / 1.12) * ph;
        el("line", { x1: pad.l, y1: yOf(1), x2: pad.l + pw, y2: yOf(1), stroke: "#9ca3af", "stroke-width": 0.9 }, g);
        const rows = labs.figS7b;
        const band = rows.map((r, i) => `${i === 0 ? "M" : "L"} ${xOf(r[1]).toFixed(1)} ${yOf(r[5]).toFixed(1)}`).concat(rows.slice().reverse().map((r) => `L ${xOf(r[1]).toFixed(1)} ${yOf(r[4]).toFixed(1)}`)).join(" ") + " Z";
        el("path", { d: band, fill: Z_COLOR, opacity: 0.22 }, g);
        el("path", { d: rows.map((r, i) => `${i === 0 ? "M" : "L"} ${xOf(r[1]).toFixed(1)} ${yOf(r[3]).toFixed(1)}`).join(" "), fill: "none", stroke: Z_COLOR, "stroke-width": 1.6 }, g);
        const j10 = rows.find((r) => r[0] === 10);
        if (j10) el("circle", { cx: xOf(j10[1]), cy: yOf(j10[3]), r: 3.1, fill: Z_COLOR }, g);
        drawDualThetaAxis(svgS7, pad, pw, ph, xOf, true);
        drawInwardTicks(svgS7, pad, pw, ph, null, [0, 0.5, 1].map((v) => ({ pos: yOf(v), minor: false, label: String(v) })));
        const yl = svgMath(svgS7, 13, pad.t + ph / 2, [["Δ", "r"], ["T", "i"], ["enc", "sub"], ["(", "r"], ["β", "i"], [") / Δ", "r"], ["T", "i"], ["enc", "sub"], ["(1)", "r"]], { "text-anchor": "middle", "font-size": 9.8 });
        yl.setAttribute("transform", `rotate(-90 13 ${pad.t + ph / 2})`);
      } else if (labs.figS7a) {
        const xOf = (x) => pad.l + ((Math.log10(x) - Math.log10(0.1)) / (Math.log10(1200) - Math.log10(0.1))) * pw;
        const yOf = (y) => pad.t + ph - ((y - 0.25) / 0.82) * ph;
        el("line", { x1: pad.l, y1: yOf(1), x2: pad.l + pw, y2: yOf(1), stroke: "#9ca3af", "stroke-width": 0.9 }, g);
        for (let si = 0; si < SIZES_S7A.length; si++) {
          const n = SIZES_S7A[si];
          const pts = labs.figS7a[String(n)] || [];
          if (!pts.length) continue;
          const col = lerpHex("#c8b6d6", "#6a287e", si / (SIZES_S7A.length - 1));
          el("path", {
            d: pts.map((p, i) => `${i === 0 ? "M" : "L"} ${xOf(p[0]).toFixed(1)} ${yOf(p[1]).toFixed(1)}`).join(" "),
            fill: "none",
            stroke: col,
            "stroke-width": 1.35,
          }, g);
        }
        const xTicks = logTicksBetween(0.1, 1200, xOf);
        const yTicks = [0.25, 0.5, 0.75, 1].map((v) => ({ pos: yOf(v), minor: false, label: String(v) }));
        drawInwardTicks(svgS7, pad, pw, ph, xTicks, yTicks);
        svgMath(svgS7, pad.l, pad.t - 6, [["n", "i"], [" = 64–512", "r"]], { "font-size": 9.1 });
        svgMath(svgS7, pad.l + pw / 2, H - 6, [["2", "r"], ["nβ", "i"]], { "text-anchor": "middle", "font-size": 10.2 });
        const yl = svgMath(svgS7, 13, pad.t + ph / 2, [["T", "i"], ["enc", "sub"], ["(", "r"], ["β", "i"], [") / ", "r"], ["T", "i"], ["enc", "sub"], ["(0)", "r"]], { "text-anchor": "middle", "font-size": 9.8 });
        yl.setAttribute("transform", `rotate(-90 13 ${pad.t + ph / 2})`);
      }
    }

    const setFrontMode = (m) => {
      frontMode = m;
      if (btnRaw) btnRaw.classList.toggle("active", m === "raw");
      if (btnCol) btnCol.classList.toggle("active", m === "u");
      if (btnVar) btnVar.classList.toggle("active", m === "var");
      renderFront();
    };
    if (btnRaw) btnRaw.addEventListener("click", () => setFrontMode("raw"));
    if (btnCol) btnCol.addEventListener("click", () => setFrontMode("u"));
    if (btnVar) btnVar.addEventListener("click", () => setFrontMode("var"));
    if (btnS7b && btnS7a) {
      btnS7b.addEventListener("click", () => {
        s7Mode = "b";
        btnS7b.classList.add("active");
        btnS7a.classList.remove("active");
        renderS7();
      });
      btnS7a.addEventListener("click", () => {
        s7Mode = "a";
        btnS7a.classList.add("active");
        btnS7b.classList.remove("active");
        renderS7();
      });
    }
    betaBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        selectedBeta = btn.dataset.lab5Beta;
        toggleGroupActive(betaBtns, (b) => b.dataset.lab5Beta === selectedBeta);
        renderFront();
        renderScale();
      });
    });
    if (fitsChk) fitsChk.addEventListener("change", renderScale);
    bindSizeToggle(nBtns, SIZES_3, (sel) => {
      activeSizes = sel;
      renderFront();
    });
    toggleGroupActive(betaBtns, (b) => b.dataset.lab5Beta === selectedBeta);
    renderFront();
    render3c();
    renderScale();
    renderS7();
  }

  // ---- Lab 6: Fig. 4(a-d), Fig. S8 (7 angles x 9 sizes), and Fig. S10 (n_max) ----
  function initLab6(labs) {
    const svgPc = document.getElementById("lab6-pc-svg");
    const svgExp = document.getElementById("lab6-exp-svg");
    const svgLam = document.getElementById("lab6-lam-svg");
    const svgCol = document.getElementById("lab6-col-svg");
    const slider = document.getElementById("lab6-j");
    const valEl = document.getElementById("lab6-j-val");
    const statsEl = document.getElementById("lab6-stats");
    const presets = document.querySelectorAll("[data-lab6-j]");
    const nmaxBtns = document.querySelectorAll("[data-lab6-nmax]");
    const btnColX = document.getElementById("lab6-col-x");
    const btnColInset = document.getElementById("lab6-col-inset");
    const btnColRaw = document.getElementById("lab6-col-raw");
    const nBtns = Array.from(document.querySelectorAll("[data-lab6-n]")).map((b) => {
      b.dataset.val = b.dataset.lab6N;
      return b;
    });
    if (!svgPc || !labs.fig4a_pc) return;

    let currentJ = slider ? parseInt(slider.value, 10) : 0;
    let colJ = "49";
    let colMode = "x";
    let nmaxMode = "1024";
    let activeSizes = new Set(SIZES_S8);

    const NMAX_SHADES = { n256: 0.35, n512: 0.65, n1024: 1.0 };

    function renderTopPanels() {
      const W = 384;
      const H = 266;
      const pad = { l: 48, r: 44, t: 34, b: 36 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;
      const thetas = labs.fig4a_pc.map((r) => r[1]);
      const xOf = (th) => pad.l + (th / (Math.PI / 2)) * pw;
      const curTheta = thetas[currentJ];

      const yPc = (p) => pad.t + ph - ((p - 0.12) / 0.29) * ph;
      clear(svgPc);
      svgPc.setAttribute("viewBox", `0 0 ${W} ${H}`);
      drawFrame(svgPc, pad, pw, ph);
      const clip1 = addClip(svgPc, "clip-4a", pad, pw, ph);
      const g1 = el("g", { "clip-path": clip1 }, svgPc);

      el("line", { x1: pad.l, y1: yPc(0.1447), x2: pad.l + pw, y2: yPc(0.1447), stroke: BETA0, "stroke-width": 0.9, "stroke-dasharray": "4 3" }, g1);
      el("line", { x1: pad.l, y1: yPc(0.376), x2: pad.l + pw, y2: yPc(0.376), stroke: BETA1, "stroke-width": 0.9, "stroke-dasharray": "4 3" }, g1);

      const nkeys = nmaxMode === "all" ? ["n256", "n512", "n1024"] : [`n${nmaxMode}`];
      if (nmaxMode === "1024" || !labs.figS10) {
        const rows = labs.fig4a_pc;
        const band = rows.map((r, i) => `${i === 0 ? "M" : "L"} ${xOf(r[1]).toFixed(1)} ${yPc(r[5]).toFixed(1)}`).concat(rows.slice().reverse().map((r) => `L ${xOf(r[1]).toFixed(1)} ${yPc(r[4]).toFixed(1)}`)).join(" ") + " Z";
        el("path", { d: band, fill: INK, opacity: 0.18 }, g1);
        el("path", { d: rows.map((r, i) => `${i === 0 ? "M" : "L"} ${xOf(r[1]).toFixed(1)} ${yPc(r[3]).toFixed(1)}`).join(" "), fill: "none", stroke: INK, "stroke-width": 1.6 }, g1);
      } else {
        for (const nk of nkeys) {
          const rows = labs.figS10.p_c[nk];
          const op = NMAX_SHADES[nk];
          const band = rows.map((r, i) => `${i === 0 ? "M" : "L"} ${xOf(thetas[r[0]]).toFixed(1)} ${yPc(r[3]).toFixed(1)}`).concat(rows.slice().reverse().map((r) => `L ${xOf(thetas[r[0]]).toFixed(1)} ${yPc(r[2]).toFixed(1)}`)).join(" ") + " Z";
          el("path", { d: band, fill: "#4b5563", opacity: op * 0.16 }, g1);
          el("path", { d: rows.map((r, i) => `${i === 0 ? "M" : "L"} ${xOf(thetas[r[0]]).toFixed(1)} ${yPc(r[1]).toFixed(1)}`).join(" "), fill: "none", stroke: INK, "stroke-width": nk === "n1024" ? 1.7 : 1.25, opacity: op }, g1);
        }
      }

      const curPc = labs.fig4a_pc[currentJ];
      el("line", { x1: xOf(curTheta), y1: pad.t, x2: xOf(curTheta), y2: pad.t + ph, stroke: "#6b7280", "stroke-width": 0.9, "stroke-dasharray": "3 3" }, g1);
      el("circle", { cx: xOf(curTheta), cy: yPc(curPc[3]), r: 3.4, fill: currentJ === 0 ? BETA0 : currentJ === 49 ? BETA1 : INK }, g1);
      drawDualThetaAxis(svgPc, pad, pw, ph, xOf, true);
      drawInwardTicks(svgPc, pad, pw, ph, null, [0.15, 0.25, 0.35].map((p) => ({ pos: yPc(p), minor: false, label: p.toFixed(2) })));
      const yl1 = svgMath(svgPc, 13, pad.t + ph / 2, [["p", "i"], ["c", "isub"]], { "text-anchor": "middle", "font-size": 10.5 });
      yl1.setAttribute("transform", `rotate(-90 13 ${pad.t + ph / 2})`);

      const nuMax = nmaxMode === "256" || nmaxMode === "all" ? 3.8 : 3.2;
      const zMin = nmaxMode === "256" || nmaxMode === "all" ? -0.35 : 0.08;
      const yNu = (v) => pad.t + ph - ((v - 0.95) / (nuMax - 0.95)) * ph;
      const yZ = (v) => pad.t + ph - ((v - zMin) / (1.12 - zMin)) * ph;
      clear(svgExp);
      svgExp.setAttribute("viewBox", `0 0 ${W} ${H}`);
      drawFrame(svgExp, pad, pw, ph);
      const clip2 = addClip(svgExp, "clip-4b", pad, pw, ph);
      const g2 = el("g", { "clip-path": clip2 }, svgExp);

      if (nmaxMode === "1024" || !labs.figS10) {
        const er = labs.fig4b_exp;
        const nuBand = er.map((r, i) => `${i === 0 ? "M" : "L"} ${xOf(thetas[r[0]]).toFixed(1)} ${yNu(r[3]).toFixed(1)}`).concat(er.slice().reverse().map((r) => `L ${xOf(thetas[r[0]]).toFixed(1)} ${yNu(r[2]).toFixed(1)}`)).join(" ") + " Z";
        el("path", { d: nuBand, fill: NU_COLOR, opacity: 0.24 }, g2);
        el("path", { d: er.map((r, i) => `${i === 0 ? "M" : "L"} ${xOf(thetas[r[0]]).toFixed(1)} ${yNu(r[1]).toFixed(1)}`).join(" "), fill: "none", stroke: NU_COLOR, "stroke-width": 1.6 }, g2);

        const zBand = er.map((r, i) => `${i === 0 ? "M" : "L"} ${xOf(thetas[r[0]]).toFixed(1)} ${yZ(r[6]).toFixed(1)}`).concat(er.slice().reverse().map((r) => `L ${xOf(thetas[r[0]]).toFixed(1)} ${yZ(r[5]).toFixed(1)}`)).join(" ") + " Z";
        el("path", { d: zBand, fill: Z_COLOR, opacity: 0.24 }, g2);
        el("path", { d: er.map((r, i) => `${i === 0 ? "M" : "L"} ${xOf(thetas[r[0]]).toFixed(1)} ${yZ(r[4]).toFixed(1)}`).join(" "), fill: "none", stroke: Z_COLOR, "stroke-width": 1.6 }, g2);
      } else {
        for (const nk of nkeys) {
          const op = NMAX_SHADES[nk];
          const rn = labs.figS10.nu[nk];
          const rz = labs.figS10.z[nk];
          el("path", { d: rn.map((r, i) => `${i === 0 ? "M" : "L"} ${xOf(thetas[r[0]]).toFixed(1)} ${yNu(r[1]).toFixed(1)}`).join(" "), fill: "none", stroke: NU_COLOR, "stroke-width": nk === "n1024" ? 1.7 : 1.15, opacity: op }, g2);
          el("path", { d: rz.map((r, i) => `${i === 0 ? "M" : "L"} ${xOf(thetas[r[0]]).toFixed(1)} ${yZ(r[1]).toFixed(1)}`).join(" "), fill: "none", stroke: Z_COLOR, "stroke-width": nk === "n1024" ? 1.7 : 1.15, opacity: op }, g2);
        }
      }

      const curE = labs.fig4b_exp[currentJ];
      el("line", { x1: xOf(curTheta), y1: pad.t, x2: xOf(curTheta), y2: pad.t + ph, stroke: "#6b7280", "stroke-width": 0.9, "stroke-dasharray": "3 3" }, g2);
      el("circle", { cx: xOf(curTheta), cy: yNu(curE[1]), r: 3.2, fill: NU_COLOR }, g2);
      el("circle", { cx: xOf(curTheta), cy: yZ(curE[4]), r: 3.2, fill: Z_COLOR }, g2);

      drawDualThetaAxis(svgExp, pad, pw, ph, xOf, true);
      drawInwardTicks(
        svgExp,
        pad,
        pw,
        ph,
        null,
        [1, 1.5, 2, 2.5, 3, 3.5].filter((v) => v <= nuMax).map((v) => ({ pos: yNu(v), minor: false, label: v.toFixed(1), color: NU_COLOR })),
        { leftColor: NU_COLOR, rightColor: Z_COLOR, rightTicks: false }
      );
      for (const zv of [0, 0.2, 0.4, 0.6, 0.8, 1.0].filter((v) => v >= zMin)) {
        drawTick(svgExp, pad.l + pw, yZ(zv), "r", 3.8, Z_COLOR);
        svgText(svgExp, pad.l + pw + 5, yZ(zv) + 3.2, zv.toFixed(1), { "font-size": 9.1, fill: Z_COLOR });
      }
      const yl2 = svgMath(svgExp, 13, pad.t + ph / 2, [["ν", "i"]], { "text-anchor": "middle", "font-size": 10.5, fill: NU_COLOR });
      yl2.setAttribute("transform", `rotate(-90 13 ${pad.t + ph / 2})`);
      const yr2 = svgMath(svgExp, W - 9, pad.t + ph / 2, [["z", "i"]], { "text-anchor": "middle", "font-size": 10.5, fill: Z_COLOR });
      yr2.setAttribute("transform", `rotate(-90 ${W - 9} ${pad.t + ph / 2})`);

      if (svgLam && labs.fig4a_inset) {
        const yL = (g) => pad.t + ph - (Math.log10(Math.max(1, g)) / Math.log10(300)) * ph;
        clear(svgLam);
        svgLam.setAttribute("viewBox", `0 0 ${W} ${H}`);
        drawFrame(svgLam, pad, pw, ph);
        const clip3 = addClip(svgLam, "clip-lam", pad, pw, ph);
        const g3 = el("g", { "clip-path": clip3 }, svgLam);
        for (const [, obj] of Object.entries(labs.fig4a_inset)) {
          if (!obj || !obj.pts) continue;
          el("path", {
            d: obj.pts.map((p, i) => `${i === 0 ? "M" : "L"} ${xOf(thetas[p[0]]).toFixed(1)} ${yL(p[1]).toFixed(1)}`).join(" "),
            fill: "none",
            stroke: obj.color,
            "stroke-width": 1.5,
          }, g3);
        }
        el("line", { x1: xOf(curTheta), y1: pad.t, x2: xOf(curTheta), y2: pad.t + ph, stroke: "#6b7280", "stroke-width": 0.9, "stroke-dasharray": "3 3" }, g3);
        drawDualThetaAxis(svgLam, pad, pw, ph, xOf, true);
        drawInwardTicks(svgLam, pad, pw, ph, null, [1, 10, 100].map((v) => ({
          pos: yL(v),
          minor: false,
          tokens: v === 1 ? [["1", "r"]] : v === 10 ? [["10", "r"]] : [["10", "r"], ["2", "sup"]],
        })));
        const yl3 = svgMath(svgLam, 13, pad.t + ph / 2, [["λ", "i"], ["2", "sub"], ["(", "r"], ["θ", "i"], [") / ", "r"], ["λ", "i"], ["2", "sub"], ["(0)", "r"]], { "text-anchor": "middle", "font-size": 9.8 });
        yl3.setAttribute("transform", `rotate(-90 13 ${pad.t + ph / 2})`);
      }

      const g256 = labs.fig4a_inset && labs.fig4a_inset["256"] ? labs.fig4a_inset["256"].pts.find((p) => p[0] === currentJ) : null;
      setMathHtml(valEl, `\\(j = ${currentJ} \\cdot \\beta = ${curPc[2].toFixed(3)}\\)`);
      setMathHtml(
        statsEl,
        [
          `<span class="stat-chip">\\(\\theta\\): <strong>${curTheta.toFixed(3)} rad</strong></span>`,
          `<span class="stat-chip">\\(p_c\\): <strong>${curPc[3].toFixed(4)}</strong></span>`,
          `<span class="stat-chip">\\(\\nu\\): <strong style="color:${NU_COLOR}">${curE[1].toFixed(2)}</strong></span>`,
          `<span class="stat-chip">\\(z\\): <strong style="color:${Z_COLOR}">${curE[4].toFixed(2)}</strong></span>`,
          g256 ? `<span class="stat-chip">\\(\\lambda_2\\) gain (\\(n = 256\\)): <strong>\\(${g256[1].toFixed(1)}\\times\\)</strong></span>` : "",
        ].join("")
      );
      toggleGroupActive(presets, (b) => b.dataset.lab6J === String(currentJ));
    }

    function renderCollapse() {
      if (!svgCol || !labs.figS8 || !labs.figS8[colJ]) return;
      const d = labs.figS8[colJ];
      const W = 384;
      const H = 266;
      const pad = { l: 54, r: 16, t: 24, b: 36 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;

      const xIdx = colMode === "x" ? 1 : 0;
      const yIdx = colMode === "x" ? 2 : colMode === "inset" ? 4 : 3;

      let xMin = Infinity;
      let xMax = -Infinity;
      let yMin = Infinity;
      let yMax = -Infinity;
      for (const n of SIZES_S8) {
        if (!activeSizes.has(n)) continue;
        for (const p of d.sizes[String(n)] || []) {
          const xv = p[xIdx];
          const yv = p[yIdx];
          if (yv <= 0) continue;
          if (xv < xMin) xMin = xv;
          if (xv > xMax) xMax = xv;
          if (yv < yMin) yMin = yv;
          if (yv > yMax) yMax = yv;
        }
      }
      if (!Number.isFinite(xMin)) return;
      const xPad = (xMax - xMin) * 0.05 || 0.1;
      xMin -= xPad;
      xMax += xPad;
      yMin *= 0.82;
      yMax *= 1.25;

      const xOf = (v) => pad.l + ((v - xMin) / (xMax - xMin)) * pw;
      const yOf = (v) => pad.t + ph - ((Math.log10(Math.max(yMin, v)) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin))) * ph;

      clear(svgCol);
      svgCol.setAttribute("viewBox", `0 0 ${W} ${H}`);
      drawFrame(svgCol, pad, pw, ph);
      const clip = addClip(svgCol, "clip-4cd", pad, pw, ph);
      const g = el("g", { "clip-path": clip }, svgCol);

      if (colMode !== "x") {
        el("line", { x1: xOf(d.p_c), y1: pad.t, x2: xOf(d.p_c), y2: pad.t + ph, stroke: "#555555", "stroke-width": 0.9, "stroke-dasharray": "4 3" }, g);
      }

      for (let si = 0; si < SIZES_S8.length; si++) {
        const n = SIZES_S8[si];
        if (!activeSizes.has(n)) continue;
        const pts = (d.sizes[String(n)] || []).slice().sort((a, b) => a[xIdx] - b[xIdx]);
        if (!pts.length) continue;
        const col = lerpHex(tintWhite(d.color, 0.30), d.color, si / (SIZES_S8.length - 1));
        if (colMode !== "x") {
          el("path", { d: pts.map((p, i) => `${i === 0 ? "M" : "L"} ${xOf(p[xIdx]).toFixed(1)} ${yOf(p[yIdx]).toFixed(1)}`).join(" "), fill: "none", stroke: col, "stroke-width": 1.25 }, g);
        }
        for (const p of pts) {
          el("circle", { cx: xOf(p[xIdx]), cy: yOf(p[yIdx]), r: colMode === "x" ? 2.2 : 1.3, fill: col, opacity: 0.92 }, g);
        }
      }

      const xTicks = [];
      const nXTicks = 4;
      for (let i = 0; i <= nXTicks; i++) {
        const v = xMin + (i / nXTicks) * (xMax - xMin);
        xTicks.push({ pos: xOf(v), minor: false, label: colMode === "x" ? v.toFixed(1) : v.toFixed(2) });
      }
      const yTicks = logTicksBetween(yMin, yMax, yOf);
      drawInwardTicks(svgCol, pad, pw, ph, xTicks, yTicks);
      svgMath(svgCol, pad.l, pad.t - 6, [["j", "i"], [` = ${d.j} (`, "r"], ["β", "i"], [` = ${d.beta.toFixed(3)}), `, "r"], ["p", "i"], ["c", "isub"], [` = ${d.p_c.toFixed(4)}`, "r"]], { "font-size": 9.0 });
      if (colMode === "x") {
        svgMath(svgCol, pad.l + pw / 2, H - 6, [["(", "r"], ["δ", "i"], [" + ", "r"], ["bδ", "i"], ["2", "sup"], [") ", "r"], ["n", "i"], ["1/ν", "sup"]], { "text-anchor": "middle", "font-size": 9.8 });
      } else {
        svgMath(svgCol, pad.l + pw / 2, H - 6, [["p", "i"]], { "text-anchor": "middle", "font-size": 9.8 });
      }
      const yTok =
        colMode === "x"
          ? [["med ", "r"], ["τ", "i"], ["1", "sub"], [" / (", "r"], ["n", "i"], ["z", "isup"], [" e", "i"], ["n", "isup"], ["−ω", "sup"], ["G", "isup"], [")", "r"]]
          : colMode === "inset"
          ? [["med ", "r"], ["τ", "i"], ["1", "sub"], [" / ", "r"], ["n", "i"], ["z", "isup"]]
          : [["med ", "r"], ["τ", "i"], ["1", "sub"]];
      const yl = svgMath(svgCol, 13, pad.t + ph / 2, yTok, { "text-anchor": "middle", "font-size": 9.5 });
      yl.setAttribute("transform", `rotate(-90 13 ${pad.t + ph / 2})`);
    }

    presets.forEach((btn) => {
      btn.addEventListener("click", () => {
        currentJ = parseInt(btn.dataset.lab6J, 10);
        if (slider) slider.value = String(currentJ);
        colJ = btn.dataset.lab6J;
        renderTopPanels();
        renderCollapse();
      });
    });
    if (slider) {
      slider.addEventListener("input", () => {
        currentJ = parseInt(slider.value, 10);
        if (labs.figS8 && labs.figS8[String(currentJ)]) colJ = String(currentJ);
        renderTopPanels();
        renderCollapse();
      });
    }
    nmaxBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        nmaxMode = btn.dataset.lab6Nmax;
        toggleGroupActive(nmaxBtns, (b) => b.dataset.lab6Nmax === nmaxMode);
        renderTopPanels();
      });
    });
    const setColMode = (m) => {
      colMode = m;
      if (btnColX) btnColX.classList.toggle("active", m === "x");
      if (btnColInset) btnColInset.classList.toggle("active", m === "inset");
      if (btnColRaw) btnColRaw.classList.toggle("active", m === "raw");
      renderCollapse();
    };
    if (btnColX) btnColX.addEventListener("click", () => setColMode("x"));
    if (btnColInset) btnColInset.addEventListener("click", () => setColMode("inset"));
    if (btnColRaw) btnColRaw.addEventListener("click", () => setColMode("raw"));
    bindSizeToggle(nBtns, SIZES_S8, (sel) => {
      activeSizes = sel;
      renderCollapse();
    });
    toggleGroupActive(nmaxBtns, (b) => b.dataset.lab6Nmax === nmaxMode);
    renderTopPanels();
    renderCollapse();
  }

  window.SWMIPT_INIT_LABS = function (labs) {
    if (!labs) return;
    initLab1(labs);
    initLab2(labs);
    initLab3(labs);
    initLab4(labs);
    initLab5(labs);
    initLab6(labs);
  };
})();
