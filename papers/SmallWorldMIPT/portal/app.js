/* Application logic for the arXiv:2611.31224 wiki and replication walkthrough. */
(function () {
  "use strict";

  const CAT = window.SWMIPT_CATALOG;
  const MAN = window.SWMIPT_REPLICATION_MANIFEST || null;

  let currentShell = "ps";
  let currentGroup = "all";
  let currentFilteredIds = [];
  let currentLightboxIdx = -1;

  const LAB_ANCHORS = {
    lab1: "sec-graphs",
    lab2: "sec-circuit",
    lab3: "sec-codes",
    lab4: "sec-erasure",
    lab5: "sec-front",
    lab6: "sec-fss",
  };

  const COMMANDS = {
    ps: {
      install: `# From the root of your SparseGF2 checkout (.venv activated):\npython -m pip install -e ".[test]"          # installs SparseGF2 + stim, pytest, networkx\ncd papers\\SmallWorldMIPT\npython -m pip install -r requirements.txt   # pinned numpy, matplotlib, scipy, pymupdf`,
      level1: `python reproduce.py check`,
      level2Fast: `python reproduce.py check-data iid-erasure prefix-iar rate-distance astar-large --parallel 4`,
      level2All: `python reproduce.py check-data --parallel 6`,
      level3: `python reproduce.py analysis figS5 --data path\\to\\datasets\npython reproduce.py analysis fig3 --data path\\to\\datasets`,
      custom: `python reproduce.py custom-demo`,
    },
    bash: {
      install: `# From the root of your SparseGF2 checkout (venv activated):\npython -m pip install -e ".[test]"          # installs SparseGF2 + stim, pytest, networkx\ncd papers/SmallWorldMIPT\npython -m pip install -r requirements.txt   # pinned numpy, matplotlib, scipy, pymupdf`,
      level1: `python reproduce.py check`,
      level2Fast: `python reproduce.py check-data iid-erasure prefix-iar rate-distance astar-large --parallel 4`,
      level2All: `python reproduce.py check-data --parallel 6`,
      level3: `python reproduce.py analysis figS5 --data /path/to/datasets\npython reproduce.py analysis fig3 --data /path/to/datasets`,
      custom: `python reproduce.py custom-demo`,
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
    btn.textContent = "Copied";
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

  function renderDatasetsTable() {
    const tbody = document.getElementById("datasets-tbody");
    if (!tbody) return;
    tbody.innerHTML = CAT.datasets
      .map((d) => {
        const note = d.legacy_note
          ? `<div class="subtle" style="font-size:0.74rem;margin-top:2px">${escapeHtml(d.legacy_note)}</div>`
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
      <button class="modal-btn" type="button" id="lb-prev">&larr; Prev</button>
      <button class="modal-btn" type="button" id="lb-next">Next &rarr;</button>
      <a class="modal-btn" href="${escapeHtml(fig.paper_pdf)}" target="_blank">Paper PDF</a>
      <a class="modal-btn" href="${escapeHtml(fig.readme)}" target="_blank">Figure README</a>
      <a class="modal-btn" href="${escapeHtml(fig.analysis_readme)}" target="_blank">Analysis README</a>`;
    if (cap) {
      const panels = (fig.panels || [])
        .map(([p, desc]) => `<li><strong>(${escapeHtml(p)})</strong> ${escapeHtml(desc)}</li>`)
        .join("");
      cap.innerHTML = `<p style="margin:0 0 6px">${escapeHtml(fig.plain)}</p>
        <p style="margin:0 0 6px"><strong>Key result:</strong> ${escapeHtml(fig.takeaway)}</p>
        <ul class="panel-list">${panels}</ul>
        <p class="small subtle" style="margin:8px 0 0"><strong>Analysis note:</strong> ${escapeHtml(fig.analysis_note || "")}</p>`;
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
      grid.innerHTML = `<p class="muted" style="padding:14px 0">No figures match "${escapeHtml(searchEl.value)}".</p>`;
      return;
    }

    grid.innerHTML = filtered
      .map((fig) => {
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
              <div><a href="${escapeHtml(c.path)}" target="_blank"><code>${escapeHtml(c.name)}</code></a> <span class="subtle small">(${c.rows.toLocaleString()} rows)</span></div>
              <div class="table-wrap"><table><thead><tr>${hdr}</tr></thead><tbody>${body}</tbody></table></div>
            </div>`;
          })
          .join("");
        const targetSec = fig.lab_id && LAB_ANCHORS[fig.lab_id] ? LAB_ANCHORS[fig.lab_id] : null;

        return `<article class="fig-index-row">
          <div class="fig-index-thumb" data-zoom="${escapeHtml(fig.id)}">
            <img src="${escapeHtml(fig.preview)}" alt="${escapeHtml(fig.label + ": " + fig.title)}" loading="lazy">
          </div>
          <div class="fig-index-body">
            <h3 class="fig-index-title"><span>${escapeHtml(fig.label)}</span>${escapeHtml(fig.title)}</h3>
            <p class="muted">${escapeHtml(fig.plain)}</p>
            <p><strong>Key result:</strong> ${escapeHtml(fig.takeaway)}</p>
            <p class="small subtle">Data: ${fig.datasets.map((d) => `<code>${escapeHtml(d)}</code>`).join(", ")} &middot; Analysis runtime: ${escapeHtml(fig.runtime)}</p>
            <div class="fig-index-links">
              <button class="link-btn" type="button" data-zoom="${escapeHtml(fig.id)}">Enlarge</button>
              <span>&middot;</span>
              <a href="${escapeHtml(fig.paper_pdf)}" target="_blank">Paper PDF</a>
              <span>&middot;</span>
              <a href="${escapeHtml(fig.readme)}" target="_blank">Figure README</a>
              <span>&middot;</span>
              <a href="${escapeHtml(fig.analysis_readme)}" target="_blank">Analysis README</a>
              ${targetSec ? `<span>&middot;</span><a href="#${escapeHtml(targetSec)}">Interactive plot &uarr;</a>` : ""}
              <span>&middot;</span>
              <button class="link-btn" type="button" data-copy="python reproduce.py check ${escapeHtml(fig.id)}">Copy check cmd</button>
            </div>
            <details>
              <summary>Panels, scripts &amp; CSV previews (${fig.csvs.length} file${fig.csvs.length === 1 ? "" : "s"})</summary>
              <ul class="panel-list">${panelHtml}</ul>
              <p class="small muted" style="margin:6px 0">
                ${escapeHtml(fig.analysis_note || "")}<br>
                Plot: <a href="${escapeHtml(fig.make_script)}" target="_blank"><code>${escapeHtml(fig.make_script)}</code></a> &middot;
                Analysis: <a href="${escapeHtml(fig.analysis_script)}" target="_blank"><code>${escapeHtml(fig.analysis_script)}</code></a>
              </p>
              ${csvHtml}
            </details>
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
    grid.querySelectorAll("[data-copy]").forEach((btn) => {
      btn.addEventListener("click", () => copyText(btn.dataset.copy, btn));
    });
  }

  function renderVerificationLog() {
    const container = document.getElementById("verification-content");
    if (!container) return;
    if (!MAN) {
      container.innerHTML = `<p class="muted">No local verification receipts found yet. Run <code>python reproduce.py check</code> (or <code>check-data</code>, <code>analysis</code>, <code>custom-demo</code>) to generate <code>replicated/manifest.js</code> and <code>replicated/INDEX.md</code>, then reload this page.</p>`;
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
          .join(" &middot; ") || `<span class="status-idle">&mdash;</span>`;
        const pxCell = pc
          ? pc.same
            ? `<span class="status-pass">pass (0 diff)</span>`
            : `<span class="status-fail">fail (${escapeHtml(pc.note)})</span>`
          : `<span class="status-idle">&mdash;</span>`;
        const acCell = ac
          ? ac.ok
            ? `<span class="status-pass">${ac.partial ? "partial" : "pass"}</span> <span class="small muted">${escapeHtml(ac.summary || "")}</span>`
            : `<span class="status-fail">fail</span> <span class="small muted">${escapeHtml(ac.summary || "")}</span>`
          : `<span class="status-idle">&mdash;</span>`;
        return `<tr>
          <td><strong>${escapeHtml(f.label)}</strong> <code>${escapeHtml(f.id)}</code></td>
          <td>${links}</td>
          <td>${pxCell}</td>
          <td>${acCell}</td>
        </tr>`;
      })
      .join("");

    const simKeys = Object.keys(MAN.simulations || {}).sort();
    const simRows = simKeys.length
      ? simKeys
          .map((name) => {
            const r = MAN.simulations[name];
            return `<tr>
              <td><code>${escapeHtml(name)}</code></td>
              <td>${r.ok ? `<span class="status-pass">pass</span>` : `<span class="status-fail">fail</span>`}</td>
              <td>${r.compared}/${r.total}</td>
              <td>${Number(r.minutes || 0).toFixed(2)} min</td>
              <td><code>${escapeHtml(r.mode || "")}</code></td>
            </tr>`;
          })
          .join("")
      : `<tr><td colspan="5" class="muted">No simulation digest checks recorded yet.</td></tr>`;

    let demoHtml = "";
    if (MAN.custom_demo) {
      const dRows = (MAN.custom_demo.rows || [])
        .map(
          (r) => `<tr>
            <td>${escapeHtml(r.label)}</td>
            <td><code>${escapeHtml(r.schedule)}</code></td>
            <td>${r.lambda2}</td>
            <td>${r.mean_path_length ?? "&mdash;"}</td>
            <td>${r.q_plus}</td>
            <td>${r.rate_k_over_n}</td>
            <td>${r.exposed_ell_over_n}</td>
            <td>${r.pf_at_e}</td>
          </tr>`
        )
        .join("");
      demoHtml = `
        <h4>Custom geometry demo</h4>
        <p class="small muted">
          <code>n = ${MAN.custom_demo.n}</code>, <code>p = ${MAN.custom_demo.p}</code>,
          <code>T = ${MAN.custom_demo.layers}</code> layers,
          ${MAN.custom_demo.trajectories_per_geometry} trajectories per geometry &middot;
          <a href="replicated/custom_geometries/summary.csv" target="_blank">summary.csv</a> &middot;
          <a href="replicated/custom_geometries/custom_graph.npz" target="_blank">custom_graph.npz</a> &middot;
          <a href="replicated/custom_geometries/custom_graph.json" target="_blank">custom_graph.json</a>
        </p>
        <img class="demo-img" src="replicated/custom_geometries/geometry_comparison.png" alt="Custom geometry comparison">
        <div class="table-wrap"><table>
          <thead><tr><th>Geometry</th><th>Schedule</th><th>&lambda;<sub>2</sub></th><th>Path</th><th>q+</th><th>k/n</th><th>&ell;/n</th><th>P<sub>f</sub>(e)</th></tr></thead>
          <tbody>${dRows}</tbody>
        </table></div>`;
    }

    container.innerHTML = `
      <p class="small muted">
        Reads <code>replicated/manifest.js</code>, updated whenever you run <code>reproduce.py</code>.
        Plain-text index: <a href="replicated/INDEX.md" target="_blank"><code>replicated/INDEX.md</code></a> &middot;
        Raw JSON: <a href="replicated/manifest.json" target="_blank"><code>replicated/manifest.json</code></a>.
      </p>
      <div class="verif-meta">
        Updated ${escapeHtml(MAN.generated_at)} &middot;
        Figures ${s.figures_pixel_ok}/${s.figures_total} &middot;
        Digests ${s.datasets_ok}/${s.datasets_total} &middot;
        Analysis CSVs ${s.analysis_ok}/${s.figures_total}<br>
        Python ${escapeHtml(v.python)} &middot;
        NumPy ${escapeHtml(v.numpy)} &middot;
        Matplotlib ${escapeHtml(v.matplotlib)} &middot;
        SciPy ${escapeHtml(v.scipy)} &middot;
        PyMuPDF ${escapeHtml(v.pymupdf)} &middot;
        SparseGF2 ${escapeHtml(v.sparsegf2)}
      </div>
      <h4>Figures and analysis CSVs</h4>
      <div class="table-wrap"><table>
        <thead><tr><th>Figure</th><th>Rebuilt files</th><th>Pixel check (150 dpi)</th><th>Analysis CSV check</th></tr></thead>
        <tbody>${figRows}</tbody>
      </table></div>
      <h4>Simulation digest checks</h4>
      <div class="table-wrap"><table>
        <thead><tr><th>Dataset</th><th>Status</th><th>Conditions</th><th>Runtime</th><th>Mode</th></tr></thead>
        <tbody>${simRows}</tbody>
      </table></div>
      ${demoHtml}`;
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

  function initScrollSpy() {
    const links = Array.from(document.querySelectorAll(".wiki-toc .toc-link"));
    if (!links.length) return;
    const items = [];
    for (const a of links) {
      const id = (a.getAttribute("href") || "").replace(/^#/, "");
      const el = id ? document.getElementById(id) : null;
      if (el) items.push({ id, a, el });
    }
    const setActive = (id) => {
      for (const it of items) it.a.classList.toggle("active", it.id === id);
    };
    let ticking = false;
    const update = () => {
      ticking = false;
      if (!items.length) return;
      const offset = 120;
      let activeId = items[0].id;
      for (const it of items) {
        if (it.el.getBoundingClientRect().top <= offset) {
          activeId = it.id;
        }
      }
      if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4) {
        activeId = items[items.length - 1].id;
      }
      setActive(activeId);
    };
    window.addEventListener("scroll", () => {
      if (!ticking) {
        ticking = true;
        requestAnimationFrame(update);
      }
    }, { passive: true });
    update();

    const mobileToc = document.querySelector(".mobile-toc");
    if (mobileToc) {
      mobileToc.querySelectorAll("a").forEach((a) => {
        a.addEventListener("click", () => {
          mobileToc.open = false;
        });
      });
    }
  }

  function init() {
    if (!CAT) return;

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

    renderDatasetsTable();
    renderGallery();
    renderVerificationLog();
    initScrollSpy();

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
