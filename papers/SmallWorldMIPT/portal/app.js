/* Application logic for the arXiv:2611.31224 Replication Hub & Educational Companion. */
(function () {
  "use strict";

  const CAT = window.SWMIPT_CATALOG;
  const MAN = window.SWMIPT_REPLICATION_MANIFEST || null;

  let currentShell = "ps";
  let currentGroup = "all";
  let currentFilteredIds = [];
  let currentLightboxIdx = -1;

  const COMMANDS = {
    ps: {
      install: `# From the root of your SparseGF2 checkout (.venv activated):\npython -m pip install -e ".[test]"          # installs SparseGF2 + stim, pytest, networkx\ncd papers\\SmallWorldMIPT\npython -m pip install -r requirements.txt   # pinned numpy, matplotlib, scipy, pymupdf`,
      level1: `python reproduce.py check`,
      level2Fast: `python reproduce.py check-data iid-erasure prefix-iar rate-distance astar-large --parallel 4`,
      level2All: `python reproduce.py check-data --parallel 4`,
      level3: `python reproduce.py analysis figS5 --data path\\to\\datasets\npython reproduce.py analysis fig3 --data path\\to\\datasets`,
      custom: `python reproduce.py custom-demo`,
      serve: `python reproduce.py serve`,
    },
    bash: {
      install: `# From the root of your SparseGF2 checkout (venv activated):\npython -m pip install -e ".[test]"          # installs SparseGF2 + stim, pytest, networkx\ncd papers/SmallWorldMIPT\npython -m pip install -r requirements.txt   # pinned numpy, matplotlib, scipy, pymupdf`,
      level1: `python reproduce.py check`,
      level2Fast: `python reproduce.py check-data iid-erasure prefix-iar rate-distance astar-large --parallel 4`,
      level2All: `python reproduce.py check-data --parallel 4`,
      level3: `python reproduce.py analysis figS5 --data /path/to/datasets\npython reproduce.py analysis fig3 --data /path/to/datasets`,
      custom: `python reproduce.py custom-demo`,
      serve: `python reproduce.py serve`,
    },
  };

  const RECIPES = {
    brickwork: {
      title: "1D Nearest-Neighbor Brickwork",
      desc: "Even/odd alternating bonds on a periodic ring (or open chain with graphs.path). This is the standard local monitored circuit.",
      code: `from sparsegf2 import graphs, mipt

n = 32
spec = mipt.MonitoredCircuit(
    num_system=n,
    edges=graphs.cycle(n),       # use graphs.path(n) for open boundaries
    layers=64,
    measurement_rate=0.16,
    schedule="matching",         # alternates even and odd bonds (brickwork)
    reference="purification",
    checkpoints=[32, 64],
    probes=[
        mipt.code_dimension(),
        mipt.logical_sites(),
        mipt.contiguous_distance(),
        mipt.erasure_first_failure(samples=200),
        mipt.uncorrectable_region_counts(max_size=2),
    ],
)
res = spec.run(trajectories=200, seed=1)
k = res.values["code_dimension"][:, -1]
print("alive fraction:", (k > 0).mean(), "mean k/n | k>0:", k[k > 0].mean() / n)`,
    },
    alltoall: {
      title: "All-to-All & Power-Law Long-Range",
      desc: "Uniformly sample n/2 pairs from graphs.complete(n), or weight each pair by r^(-α) using graphs.power_law_weights.",
      code: `from sparsegf2 import graphs, mipt

n = 32
edges = graphs.complete(n)

# Uniform all-to-all
all_to_all = mipt.MonitoredCircuit(
    num_system=n,
    edges=edges,
    layers=64,
    measurement_rate=0.25,
    schedule="random_edges",
    reference="purification",
    probes=[mipt.code_dimension(), mipt.erasure_first_failure(samples=100)],
)

# Power-law long-range (probability proportional to r^-alpha on the ring)
long_range = mipt.MonitoredCircuit(
    num_system=n,
    edges=edges,
    edge_weights=graphs.power_law_weights(edges, n, alpha=2.0, periodic=True),
    layers=64,
    measurement_rate=0.20,
    schedule="random_edges",
    reference="purification",
    probes=[mipt.code_dimension()],
)

print("all-to-all mean k:", all_to_all.run(trajectories=64, seed=1).values["code_dimension"][:, -1].mean())
print("power-law mean k:", long_range.run(trajectories=64, seed=1).values["code_dimension"][:, -1].mean())`,
    },
    builtin: {
      title: "2D Torus, Newman-Watts, & Random Regular Expanders",
      desc: "Swap in any built-in graph family from sparsegf2.graphs and inspect its spectral gap λ₂ before simulating.",
      code: `from sparsegf2 import graphs, mipt

n = 36
torus = graphs.lattice_2d(6, 6, periodic=True)
nw = graphs.newman_watts(n, k=4, p=0.1, seed=17)
exp = graphs.random_regular(n, d=4, seed=17)

for name, g in [("2D torus", torus), ("Newman-Watts", nw), ("4-regular", exp)]:
    st = graphs.stats(g, n)
    print(f"{name:<14} lambda2={st['lambda2']:.3f}  path={st['mean_path_length']:.2f}")

res = mipt.MonitoredCircuit(
    num_system=n, edges=torus, layers=48, measurement_rate=0.15,
    schedule="random_edges", reference="purification",
    probes=[mipt.code_dimension(), mipt.erasure_first_failure(samples=100)],
).run(trajectories=100, seed=1)
print("torus mean k:", res.values["code_dimension"][:, -1].mean())`,
    },
    custom: {
      title: "Import Any Custom Graph (.npz / .json / NetworkX)",
      desc: "Turn any edge list, adjacency matrix, or NetworkX graph into a normalized SparseGF2 file reusable from Python or the CLI.",
      code: `from sparsegf2 import graphs, mipt

# 1. From raw edge pairs (or use graphs.from_networkx(G) with integer nodes 0..n-1)
edges = graphs.from_edges([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)], num_nodes=4)

# 2. Save once (.npz is compact; .json is human-readable) and reload anywhere
graphs.save("my_graph.npz", edges, num_nodes=4)
n, loaded_graphs, weights = graphs.load("my_graph.npz")

# 3. Pass loaded_graphs[0] for a single graph (or circuits_per_graph=64 with loaded_graphs).
#    In CLI JSON specs, put {"family": "file", "path": "my_graph.npz"} under "graph" and use "kind" for probes.
spec = mipt.MonitoredCircuit(
    num_system=n,
    edges=loaded_graphs[0],
    layers=16,
    measurement_rate=0.15,
    schedule="random_edges",
    reference="purification",
    probes=[mipt.code_dimension(), mipt.logical_sites()],
)
res = spec.run(trajectories=64, seed=1)
print("mean k:", res.values["code_dimension"][:, -1].mean())`,
    },
  };

  function copyText(text, btn) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(() => flashCopied(btn)).catch(() => fallbackCopy(text, btn));
    } else {
      fallbackCopy(text, btn);
    }
  }

  function fallbackCopy(text, btn) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
      flashCopied(btn);
    } catch (_err) {
      // ignore
    }
    document.body.removeChild(ta);
  }

  function flashCopied(btn) {
    if (!btn) return;
    const orig = btn.textContent;
    btn.textContent = "Copied!";
    setTimeout(() => {
      btn.textContent = orig;
    }, 1200);
  }

  function escapeHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function normSearch(s) {
    return String(s)
      .toLowerCase()
      .replace(/β/g, "beta")
      .replace(/θ/g, "theta")
      .replace(/λ₂|λ/g, "lambda")
      .replace(/τ₁|τ₀|τ/g, "tau")
      .replace(/ν/g, "nu")
      .replace(/ℓ/g, "ell")
      .replace(/χ²/g, "chi2");
  }

  function switchTab(tabId, scrollToId) {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabId}`));
    if (location.hash !== `#${tabId}`) {
      history.replaceState(null, "", `#${tabId}`);
    }
    if (scrollToId) {
      setTimeout(() => {
        const target = document.getElementById(scrollToId);
        if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
      }, 40);
    } else {
      window.scrollTo({ top: 0, behavior: "auto" });
    }
  }

  function updateShellCommands() {
    const set = COMMANDS[currentShell];
    document.querySelectorAll("[data-cmd]").forEach((pre) => {
      const key = pre.dataset.cmd;
      if (set[key]) {
        const code = pre.querySelector("code");
        if (code) code.textContent = set[key];
      }
    });
    document.querySelectorAll("[data-shell]").forEach((b) => b.classList.toggle("active", b.dataset.shell === currentShell));
  }

  function renderHeaderAndScorecard() {
    const pill = document.getElementById("header-status");
    const kpis = document.getElementById("scorecard-kpis");
    if (!MAN) {
      if (pill) {
        pill.className = "status-pill warn";
        pill.innerHTML = `<span class="status-dot"></span>No local manifest yet`;
      }
      if (kpis) {
        kpis.innerHTML = `
          <div class="kpi"><div class="kpi-val">0 / 14</div><div class="kpi-label">Figures pixel-checked</div></div>
          <div class="kpi"><div class="kpi-val">0 / 13</div><div class="kpi-label">Datasets digest-checked</div></div>
          <div class="kpi"><div class="kpi-val">0 / 14</div><div class="kpi-label">Analysis CSVs checked</div></div>
          <div class="kpi"><div class="kpi-val">ready</div><div class="kpi-label">Run reproduce.py check</div></div>`;
      }
      return;
    }
    const s = MAN.summary;
    const allFigs = s.figures_pixel_ok === s.figures_total;
    const allData = s.datasets_ok === s.datasets_total;
    if (pill) {
      pill.className = `status-pill ${allFigs && allData ? "ok" : "warn"}`;
      pill.innerHTML = `<span class="status-dot"></span>${s.figures_pixel_ok}/14 figs &middot; ${s.datasets_ok}/13 digests &middot; ${s.analysis_ok}/14 analyses`;
    }
    if (kpis) {
      kpis.innerHTML = `
        <div class="kpi"><div class="kpi-val">${s.figures_pixel_ok} / ${s.figures_total}</div><div class="kpi-label">Figures pixel-matched (150 dpi)</div></div>
        <div class="kpi"><div class="kpi-val">${s.datasets_ok} / ${s.datasets_total}</div><div class="kpi-label">Dataset digests verified</div></div>
        <div class="kpi"><div class="kpi-val">${s.analysis_ok} / ${s.figures_total}</div><div class="kpi-label">Analysis CSV sets matched</div></div>
        <div class="kpi"><div class="kpi-val">${s.custom_demo_ok ? "PASS" : "Pending"}</div><div class="kpi-label">Custom geometry demo</div></div>`;
    }
  }

  function renderDatasetsTable() {
    const tbody = document.getElementById("datasets-tbody");
    if (!tbody) return;
    tbody.innerHTML = CAT.datasets
      .map((d) => {
        const rec = MAN && MAN.simulations ? MAN.simulations[d.name] : null;
        const badge = rec
          ? rec.ok
            ? `<span class="pill-pass">PASS ${rec.compared}/${rec.total}</span>`
            : `<span class="pill-fail">FAIL</span>`
          : `<span class="pill-idle">not run</span>`;
        const note = d.legacy_note
          ? `<div class="small muted" style="font-size:0.74rem;margin-top:2px">${escapeHtml(d.legacy_note)}</div>`
          : "";
        return `<tr>
          <td><code>${escapeHtml(d.name)}</code>${note}</td>
          <td><code>${escapeHtml(d.config_display)}</code></td>
          <td>${escapeHtml(d.sizes)}</td>
          <td>${escapeHtml(d.betas)}</td>
          <td>${escapeHtml(d.graphs)}</td>
          <td><code>${escapeHtml(d.depth)}</code></td>
          <td>${escapeHtml(d.used_by)}</td>
          <td>${escapeHtml(d.check_time)}</td>
          <td>${badge}</td>
        </tr>`;
      })
      .join("");
  }

  function showLightboxAt(idx) {
    if (!currentFilteredIds.length) return;
    currentLightboxIdx = (idx + currentFilteredIds.length) % currentFilteredIds.length;
    const fid = currentFilteredIds[currentLightboxIdx];
    const fig = CAT.figures.find((f) => f.id === fid);
    if (!fig) return;
    const modal = document.getElementById("lightbox");
    const img = document.getElementById("lightbox-img");
    const title = document.getElementById("lightbox-title");
    const links = document.getElementById("lightbox-links");
    const cap = document.getElementById("lightbox-caption");
    title.textContent = `${fig.label}: ${fig.title} (${currentLightboxIdx + 1}/${currentFilteredIds.length})`;
    img.src = fig.preview;
    img.alt = `${fig.label} preview`;
    links.innerHTML = `
      <button class="btn" type="button" id="lb-prev">&larr; Prev</button>
      <button class="btn" type="button" id="lb-next">Next &rarr;</button>
      <a class="btn" href="${escapeHtml(fig.paper_pdf)}" target="_blank">Paper PDF</a>
      <a class="btn" href="${escapeHtml(fig.readme)}" target="_blank">Figure README</a>
      <a class="btn" href="${escapeHtml(fig.analysis_readme)}" target="_blank">Analysis README</a>`;
    if (cap) {
      const panels = (fig.panels || [])
        .map(([p, desc]) => `<li><strong>(${escapeHtml(p)})</strong> ${escapeHtml(desc)}</li>`)
        .join("");
      cap.innerHTML = `<p style="margin:0 0 6px">${escapeHtml(fig.plain)}</p>
        <p style="margin:0 0 6px"><strong>Key result:</strong> ${escapeHtml(fig.takeaway)}</p>
        <ul class="panel-list">${panels}</ul>
        <p class="small muted" style="margin:8px 0 0"><strong>Analysis note:</strong> ${escapeHtml(fig.analysis_note || "")}</p>`;
    }
    const prevBtn = document.getElementById("lb-prev");
    const nextBtn = document.getElementById("lb-next");
    if (prevBtn) prevBtn.addEventListener("click", () => showLightboxAt(currentLightboxIdx - 1));
    if (nextBtn) nextBtn.addEventListener("click", () => showLightboxAt(currentLightboxIdx + 1));
    modal.classList.add("open");
  }

  function renderGallery() {
    const grid = document.getElementById("fig-grid");
    const searchEl = document.getElementById("fig-search");
    if (!grid) return;
    const q = normSearch((searchEl ? searchEl.value : "").trim());

    const filtered = CAT.figures.filter((fig) => {
      if (currentGroup !== "all" && fig.group !== currentGroup) return false;
      if (!q) return true;
      const panelText = (fig.panels || []).map(([p, d]) => `${p} ${d}`).join(" ");
      const hay = normSearch(`${fig.id} ${fig.label} ${fig.title} ${fig.plain} ${fig.takeaway} ${panelText} ${fig.datasets.join(" ")}`);
      return hay.includes(q);
    });
    currentFilteredIds = filtered.map((f) => f.id);

    if (!filtered.length) {
      grid.innerHTML = `<div class="card"><p class="muted">No figures match "${escapeHtml(searchEl.value)}".</p></div>`;
      return;
    }

    grid.innerHTML = filtered
      .map((fig) => {
        const manFig = MAN && MAN.figures ? MAN.figures[fig.id] : null;
        const pxBadge = manFig && manFig.pixel_check
          ? manFig.pixel_check.same
            ? `<span class="pill-pass">0 px diff</span>`
            : `<span class="pill-fail">diff</span>`
          : fig.checks_ok
          ? `<span class="pill-idle">recorded pass</span>`
          : "";
        const anaBadge = manFig && manFig.analysis_check
          ? manFig.analysis_check.ok
            ? manFig.analysis_check.partial
              ? `<span class="pill-pass">CSV partial pass</span>`
              : `<span class="pill-pass">CSV pass</span>`
            : `<span class="pill-fail">CSV diff</span>`
          : "";
        const panelHtml = (fig.panels || [])
          .slice(0, 8)
          .map(([p, d]) => `<li><strong>(${escapeHtml(p)})</strong> ${escapeHtml(d)}</li>`)
          .join("");
        const csvHtml = fig.csvs
          .map((c) => {
            const hdr = c.columns.map((col) => `<th>${escapeHtml(col)}</th>`).join("");
            const body = c.sample
              .slice(0, 5)
              .map((row) => `<tr>${row.map((cell) => `<td>${escapeHtml(cell)}</td>`).join("")}</tr>`)
              .join("");
            return `<div class="csv-item">
              <div><a href="${escapeHtml(c.path)}" target="_blank"><code>${escapeHtml(c.name)}</code></a> <span class="muted small">(${c.rows.toLocaleString()} rows)</span></div>
              <div class="table-wrap"><table><thead><tr>${hdr}</tr></thead><tbody>${body}</tbody></table></div>
            </div>`;
          })
          .join("");

        return `<article class="fig-card">
          <div class="fig-thumb-wrap" data-zoom="${escapeHtml(fig.id)}">
            <img src="${escapeHtml(fig.preview)}" alt="${escapeHtml(fig.label + ": " + fig.title)}" loading="lazy">
          </div>
          <div class="fig-info">
            <div class="fig-top">
              <div>
                <span class="badge ${fig.group === "letter" ? "blue" : ""}">${escapeHtml(fig.label)}</span>
                ${pxBadge} ${anaBadge}
              </div>
              <span class="meta-tag">${escapeHtml(fig.runtime)}</span>
            </div>
            <h3 class="fig-title">${escapeHtml(fig.title)}</h3>
            <p class="small muted" style="margin:0">${escapeHtml(fig.plain)}</p>
            <div class="small"><strong>Key result:</strong> ${escapeHtml(fig.takeaway)}</div>
            <div class="small muted"><strong>Data:</strong> ${fig.datasets.map((d) => `<code>${escapeHtml(d)}</code>`).join(", ")}</div>
            <details>
              <summary>Panels, analysis note &amp; CSV data (${fig.csvs.length} file${fig.csvs.length === 1 ? "" : "s"})</summary>
              <ul class="panel-list" style="margin:6px 0">${panelHtml}</ul>
              <div class="small muted" style="margin:6px 0">
                ${escapeHtml(fig.analysis_note || "")}<br>
                Plot: <a href="${escapeHtml(fig.make_script)}" target="_blank"><code>${escapeHtml(fig.make_script)}</code></a> &middot;
                Analysis: <a href="${escapeHtml(fig.analysis_script)}" target="_blank"><code>${escapeHtml(fig.analysis_script)}</code></a> &middot;
                <a href="${escapeHtml(fig.readme)}" target="_blank">README</a>
              </div>
              ${csvHtml}
            </details>
            <div class="fig-actions">
              <button class="btn primary" type="button" data-zoom="${escapeHtml(fig.id)}">Enlarge</button>
              <a class="btn" href="${escapeHtml(fig.paper_pdf)}" target="_blank">Paper PDF</a>
              ${fig.lab_id ? `<button class="btn" type="button" data-goto-lab="${escapeHtml(fig.lab_id)}">Interactive Lab &rarr;</button>` : ""}
              <button class="copy-btn inline" type="button" data-copy="python reproduce.py check ${escapeHtml(fig.id)}">Copy check cmd</button>
            </div>
          </div>
        </article>`;
      })
      .join("");

    grid.querySelectorAll("[data-zoom]").forEach((el) => {
      el.addEventListener("click", () => {
        const idx = currentFilteredIds.indexOf(el.dataset.zoom);
        if (idx >= 0) showLightboxAt(idx);
      });
    });
    grid.querySelectorAll("[data-goto-lab]").forEach((btn) => {
      btn.addEventListener("click", () => switchTab("learn", btn.dataset.gotoLab));
    });
    grid.querySelectorAll("[data-copy]").forEach((btn) => {
      btn.addEventListener("click", () => copyText(btn.dataset.copy, btn));
    });
  }

  function renderReplicatedTab() {
    const container = document.getElementById("replicated-content");
    if (!container) return;
    if (!MAN) {
      container.innerHTML = `<div class="card">
        <h3>No local replication manifest found yet</h3>
        <p class="muted">Run <code>python reproduce.py check</code> (or <code>check-data</code>, <code>analysis</code>, <code>custom-demo</code>) inside <code>papers/SmallWorldMIPT/</code>. Those commands automatically populate <code>replicated/manifest.js</code> and <code>replicated/INDEX.md</code>, then reload this page to browse every verified output and receipt.</p>
      </div>`;
      return;
    }

    const v = MAN.versions;
    const s = MAN.summary;
    const figRows = CAT.figures
      .map((f) => {
        const st = MAN.figures[f.id] || {};
        const pc = st.pixel_check;
        const ac = st.analysis_check;
        const links = Object.entries(st.files || {})
          .map(([ext, path]) => `<a href="${escapeHtml(path)}" target="_blank">${ext.toUpperCase()}</a>`)
          .join(" &middot; ") || "<span class='muted'>not redrawn</span>";
        const pxCell = pc
          ? pc.same
            ? `<span class="pill-pass">PASS (0 differ)</span>`
            : `<span class="pill-fail">FAIL (${escapeHtml(pc.note)})</span>`
          : `<span class="pill-idle">not run</span>`;
        const acCell = ac
          ? ac.ok
            ? `<span class="pill-pass">${ac.partial ? "PARTIAL PASS" : "PASS"}</span> <span class="small muted">${escapeHtml(ac.summary || "")}</span>`
            : `<span class="pill-fail">FAIL</span> <span class="small muted">${escapeHtml(ac.summary || "")}</span>`
          : `<span class="pill-idle">not run</span>`;
        return `<tr>
          <td><strong>${escapeHtml(f.label)}</strong> <code>${escapeHtml(f.id)}</code></td>
          <td>${links}</td>
          <td>${pxCell}</td>
          <td>${acCell}</td>
        </tr>`;
      })
      .join("");

    const simKeys = Object.keys(MAN.simulations || {});
    const simRows = simKeys.length
      ? simKeys
          .map((name) => {
            const r = MAN.simulations[name];
            return `<tr>
              <td><code>${escapeHtml(name)}</code></td>
              <td>${r.ok ? `<span class="pill-pass">PASS</span>` : `<span class="pill-fail">FAIL</span>`}</td>
              <td>${r.compared}/${r.total}</td>
              <td>${Number(r.minutes || 0).toFixed(2)} min</td>
              <td><code>${escapeHtml(r.mode || "")}</code></td>
              <td class="small muted">${escapeHtml(r.summary || "")}</td>
            </tr>`;
          })
          .join("")
      : `<tr><td colspan="6" class="muted">No simulation digest checks recorded yet. Run <code>python reproduce.py check-data --parallel 4</code>.</td></tr>`;

    let demoHtml = `<p class="muted">Run <code>python reproduce.py custom-demo</code> to populate the 5-geometry extension comparison here.</p>`;
    if (MAN.custom_demo) {
      const dRows = (MAN.custom_demo.rows || [])
        .map(
          (r) => `<tr>
            <td>${escapeHtml(r.label)}</td>
            <td><code>${escapeHtml(r.schedule)}</code></td>
            <td>${r.lambda2}</td>
            <td>${r.mean_path_length ?? "—"}</td>
            <td>${r.q_plus}</td>
            <td>${r.rate_k_over_n}</td>
            <td>${r.exposed_ell_over_n}</td>
            <td>${r.pf_at_e}</td>
          </tr>`
        )
        .join("");
      demoHtml = `
        <p class="small muted">Generated for <code>n = ${MAN.custom_demo.n}</code>, <code>p = ${MAN.custom_demo.p}</code>, <code>T = ${MAN.custom_demo.layers}</code> layers, ${MAN.custom_demo.trajectories_per_geometry} trajectories per geometry.
        <a href="replicated/custom_geometries/summary.csv" target="_blank">summary.csv</a> &middot;
        <a href="replicated/custom_geometries/custom_graph.npz" target="_blank">custom_graph.npz</a> &middot;
        <a href="replicated/custom_geometries/custom_graph.json" target="_blank">custom_graph.json</a></p>
        <div style="text-align:center;margin:10px 0"><img src="replicated/custom_geometries/geometry_comparison.png" alt="Custom geometry comparison" style="max-width:100%;border:1px solid #d8dee6;border-radius:6px"></div>
        <div class="table-wrap"><table>
          <thead><tr><th>Geometry</th><th>Schedule</th><th>λ₂</th><th>Path</th><th>q+</th><th>k/n</th><th>ℓ/n</th><th>P<sub>f</sub>(e)</th></tr></thead>
          <tbody>${dRows}</tbody>
        </table></div>`;
    }

    container.innerHTML = `
      <div class="card">
        <h3>Replication Receipt Summary</h3>
        <p class="small muted">Last updated: <code>${escapeHtml(MAN.generated_at)}</code> &middot; Plain-Markdown index: <a href="replicated/INDEX.md" target="_blank"><code>replicated/INDEX.md</code></a> &middot; Raw JSON: <a href="replicated/manifest.json" target="_blank"><code>replicated/manifest.json</code></a></p>
        <p class="small muted">Environment: Python <code>${escapeHtml(v.python)}</code>, NumPy <code>${escapeHtml(v.numpy)}</code>, Matplotlib <code>${escapeHtml(v.matplotlib)}</code>, SciPy <code>${escapeHtml(v.scipy)}</code>, PyMuPDF <code>${escapeHtml(v.pymupdf)}</code>, SparseGF2 <code>${escapeHtml(v.sparsegf2)}</code>.</p>
        <div class="stat-strip">
          <span class="stat-chip">Figures pixel-matched: <strong>${s.figures_pixel_ok} / ${s.figures_total}</strong></span>
          <span class="stat-chip">Datasets digest-verified: <strong>${s.datasets_ok} / ${s.datasets_total}</strong></span>
          <span class="stat-chip">Analysis CSV sets matched: <strong>${s.analysis_ok} / ${s.figures_total}</strong></span>
        </div>
      </div>
      <div class="card">
        <h3>All 14 Figures &amp; Analysis Status</h3>
        <div class="table-wrap"><table>
          <thead><tr><th>Figure</th><th>Rebuilt files</th><th>Pixel check (150 dpi)</th><th>Analysis CSV check</th></tr></thead>
          <tbody>${figRows}</tbody>
        </table></div>
      </div>
      <div class="card">
        <h3>Simulation Dataset Digest Checks</h3>
        <div class="table-wrap"><table>
          <thead><tr><th>Dataset</th><th>Status</th><th>Conditions</th><th>Runtime</th><th>Mode</th><th>Summary</th></tr></thead>
          <tbody>${simRows}</tbody>
        </table></div>
      </div>
      <div class="card">
        <h3>Custom Geometry Extension Demo</h3>
        ${demoHtml}
      </div>`;
  }

  function renderRecipe(key) {
    const r = RECIPES[key];
    if (!r) return;
    document.querySelectorAll("[data-recipe]").forEach((b) => b.classList.toggle("active", b.dataset.recipe === key));
    const title = document.getElementById("recipe-title");
    const desc = document.getElementById("recipe-desc");
    const code = document.getElementById("recipe-code");
    if (title) title.textContent = r.title;
    if (desc) desc.textContent = r.desc;
    if (code) code.textContent = r.code;
  }

  function init() {
    if (!CAT) return;

    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    document.querySelectorAll("[data-goto-tab]").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.gotoTab, btn.dataset.gotoSection || null));
    });
    const hashTab = (location.hash || "").replace(/^#/, "");
    if (hashTab && document.getElementById(`tab-${hashTab}`)) {
      switchTab(hashTab);
    }

    document.querySelectorAll("[data-shell]").forEach((btn) => {
      btn.addEventListener("click", () => {
        currentShell = btn.dataset.shell;
        updateShellCommands();
      });
    });
    updateShellCommands();

    document.querySelectorAll(".cmd-wrap").forEach((wrap) => {
      const btn = wrap.querySelector(".copy-btn");
      const pre = wrap.querySelector("pre");
      if (btn && pre) {
        btn.addEventListener("click", () => copyText(pre.textContent.trim(), btn));
      }
    });

    // 3-way Reading Mode toggle (Plain English | Both | Technical)
    const guideRoot = document.getElementById("tab-learn");
    document.querySelectorAll("[data-readmode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.readmode;
        document.querySelectorAll("[data-readmode]").forEach((b) => b.classList.toggle("active", b.dataset.readmode === mode));
        if (guideRoot) {
          guideRoot.classList.toggle("mode-plain", mode === "plain");
          guideRoot.classList.toggle("mode-both", mode === "both");
          guideRoot.classList.toggle("mode-tech", mode === "tech");
        }
      });
    });

    document.querySelectorAll("[data-group]").forEach((btn) => {
      btn.addEventListener("click", () => {
        currentGroup = btn.dataset.group;
        document.querySelectorAll("[data-group]").forEach((b) => b.classList.toggle("active", b.dataset.group === currentGroup));
        renderGallery();
      });
    });
    const searchEl = document.getElementById("fig-search");
    if (searchEl) searchEl.addEventListener("input", renderGallery);

    const modal = document.getElementById("lightbox");
    const closeBtn = document.getElementById("lightbox-close");
    if (modal && closeBtn) {
      closeBtn.addEventListener("click", () => modal.classList.remove("open"));
      modal.addEventListener("click", (ev) => {
        if (ev.target === modal) modal.classList.remove("open");
      });
      document.addEventListener("keydown", (ev) => {
        if (!modal.classList.contains("open")) return;
        if (ev.key === "Escape") modal.classList.remove("open");
        if (ev.key === "ArrowLeft") showLightboxAt(currentLightboxIdx - 1);
        if (ev.key === "ArrowRight") showLightboxAt(currentLightboxIdx + 1);
      });
    }

    document.querySelectorAll("[data-recipe]").forEach((btn) => {
      btn.addEventListener("click", () => renderRecipe(btn.dataset.recipe));
    });
    renderRecipe("brickwork");

    renderHeaderAndScorecard();
    renderDatasetsTable();
    renderGallery();
    renderReplicatedTab();

    if (window.SWMIPT_INIT_LABS) {
      window.SWMIPT_INIT_LABS(CAT.labs);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
