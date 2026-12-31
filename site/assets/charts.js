/* ==========================================================================
   crypto-interp Research Board — Interactive Canvas/SVG Figures
   Zero external chart dependencies. Every plot reads real exported JSON.
   ========================================================================== */

(function () {
  "use strict";

  const C = {
    paper: "#FAF8F4",
    card: "#FFFFFF",
    tint: "#F3EFE7",
    border: "#E6E2D8",
    axis: "#C9C3B6",
    ink: "#1A1918",
    muted: "#5E5A52",
    faint: "#8C867A",
    stone: "#DCD6C8",
    teal: "#0F766E",
    tealLight: "#5EEAD4",
    amber: "#B45309",
    amberLight: "#F59E0B",
    crimson: "#BE123C",
    violet: "#6D28D9",
  };

  function setupCanvas(canvas, cssW, cssH) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    canvas.style.width = "100%";
    canvas.style.aspectRatio = `${cssW} / ${cssH}`;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return ctx;
  }

  function el(tag, attrs, children) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (k === "class") node.className = v;
        else if (k === "text") node.textContent = v;
        else if (k === "html") node.innerHTML = v;
        else if (k.startsWith("on") && typeof v === "function") {
          node.addEventListener(k.slice(2).toLowerCase(), v);
        } else {
          node.setAttribute(k, v);
        }
      }
    }
    if (children) {
      for (const ch of Array.isArray(children) ? children : [children]) {
        if (ch == null) continue;
        node.appendChild(typeof ch === "string" ? document.createTextNode(ch) : ch);
      }
    }
    return node;
  }

  function pct(v, digits = 1) {
    return v == null ? "—" : `${(v * 100).toFixed(digits)}%`;
  }

  // =========================================================================
  // 1. CLOCKS & DOUBLING HELPERS (Note 01)
  // =========================================================================

  function renderClocksAblation(stage, data) {
    let metric = "dlog10"; // "dlog10" | "energy"
    let selectedK = 20;
    const chars = data.characters;
    const byK = Object.fromEntries(chars.map((c) => [c.k, c]));

    const controls = el("div", { class: "viz-controls" });
    const tabs = el("div", { class: "viz-tabs" });
    const tabDlog = el("button", {
      class: "viz-tab is-active",
      text: "Ablation Jump (Δ log₁₀ loss)",
      onClick: () => {
        metric = "dlog10";
        tabDlog.classList.add("is-active");
        tabEng.classList.remove("is-active");
        drawAll();
      },
    });
    const tabEng = el("button", {
      class: "viz-tab",
      text: "Embedding Energy (W_E)",
      onClick: () => {
        metric = "energy";
        tabEng.classList.add("is-active");
        tabDlog.classList.remove("is-active");
        drawAll();
      },
    });
    tabs.append(tabDlog, tabEng);

    const quickPills = el("div", { class: "viz-pills" });
    const notable = [
      { k: 3, label: "k=3 (primary)", cls: "" },
      { k: 6, label: "k=6 (2×3 stealth!)", cls: "is-violet" },
      { k: 10, label: "k=10 (primary)", cls: "" },
      { k: 20, label: "k=20 (2×10 helper)", cls: "is-amber" },
      { k: 51, label: "k=51 (primary)", cls: "" },
    ];
    const pillEls = {};
    notable.forEach((n) => {
      const btn = el("button", {
        class: `viz-pill ${n.cls} ${n.k === selectedK ? "is-active" : ""}`,
        text: n.label,
        onClick: () => {
          selectedK = n.k;
          updatePills();
          drawAll();
        },
      });
      pillEls[n.k] = btn;
      quickPills.appendChild(btn);
    });
    controls.append(tabs, quickPills);

    const leftPanel = el("div", { class: "viz-panel" });
    const leftTitle = el("div", { class: "viz-panel-title" });
    const barCanvas = el("canvas", { class: "viz-canvas" });
    const legend = el("div", { class: "viz-legend" }, [
      el("span", { class: "viz-legend-item" }, [
        el("span", { class: "viz-swatch", style: `background:${C.teal}` }),
        "Primary in K",
      ]),
      el("span", { class: "viz-legend-item" }, [
        el("span", { class: "viz-swatch", style: `background:${C.amber}` }),
        "2k Helper in K",
      ]),
      el("span", { class: "viz-legend-item" }, [
        el("span", { class: "viz-swatch", style: `background:${C.violet}` }),
        "Stealth essential (outside K)",
      ]),
      el("span", { class: "viz-legend-item" }, [
        el("span", { class: "viz-swatch", style: `background:${C.stone}` }),
        "Vestigial",
      ]),
    ]);
    leftPanel.append(leftTitle, barCanvas, legend);

    const rightPanel = el("div", { class: "viz-panel" });
    const rightTitle = el("div", { class: "viz-panel-title" });
    const clockCanvas = el("canvas", { class: "viz-canvas" });
    const inspectorStats = el("div", { class: "viz-metrics-strip" });
    rightPanel.append(rightTitle, clockCanvas, inspectorStats);

    const split = el("div", { class: "viz-split" }, [leftPanel, rightPanel]);
    stage.innerHTML = "";
    stage.append(controls, split);

    function updatePills() {
      Object.entries(pillEls).forEach(([k, btn]) => {
        btn.classList.toggle("is-active", Number(k) === selectedK);
      });
    }

    function charColor(c) {
      if (c.role === "primary") return C.teal;
      if (c.role === "helper") return C.amber;
      if (c.cls === "essential") return C.violet;
      return C.stone;
    }

    const barBounds = [];

    function drawBars() {
      const W = 540,
        H = 260;
      const ctx = setupCanvas(barCanvas, W, H);
      ctx.fillStyle = C.paper;
      ctx.fillRect(0, 0, W, H);

      const pad = { l: 48, r: 14, t: 16, b: 36 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;

      const vals = chars.map((c) => (metric === "dlog10" ? c.dlog10 : c.energy));
      const maxV = Math.max(...vals, 0.1) * 1.08;
      const minV = metric === "dlog10" ? Math.min(0, ...vals) * 1.1 : 0;
      const span = maxV - minV;
      const yOf = (v) => pad.t + ph * (1 - (v - minV) / span);
      const yZero = yOf(0);

      // Grid lines
      ctx.strokeStyle = "#EAE5DA";
      ctx.lineWidth = 1;
      const nTicks = 4;
      ctx.font = "10.5px 'JetBrains Mono', monospace";
      ctx.fillStyle = C.muted;
      ctx.textAlign = "right";
      for (let i = 0; i <= nTicks; i++) {
        const v = minV + (span * i) / nTicks;
        const y = yOf(v);
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(W - pad.r, y);
        ctx.stroke();
        ctx.fillText(v.toFixed(1), pad.l - 6, y + 3.5);
      }

      // 5% energy support threshold line in energy mode
      if (metric === "energy") {
        const thresh = 0.05 * Math.max(...vals);
        const yt = yOf(thresh);
        ctx.save();
        ctx.setLineDash([4, 3]);
        ctx.strokeStyle = C.violet;
        ctx.beginPath();
        ctx.moveTo(pad.l, yt);
        ctx.lineTo(W - pad.r, yt);
        ctx.stroke();
        ctx.fillStyle = C.violet;
        ctx.textAlign = "left";
        ctx.fillText("5% K threshold (k=6 sits just below!)", pad.l + 6, yt - 5);
        ctx.restore();
      } else {
        const y2 = yOf(2.0);
        ctx.save();
        ctx.setLineDash([4, 3]);
        ctx.strokeStyle = C.crimson;
        ctx.beginPath();
        ctx.moveTo(pad.l, y2);
        ctx.lineTo(W - pad.r, y2);
        ctx.stroke();
        ctx.fillStyle = C.crimson;
        ctx.textAlign = "left";
        ctx.fillText("essential threshold (100× loss jump)", pad.l + 6, y2 - 5);
        ctx.restore();
      }

      // Zero line
      ctx.strokeStyle = C.axis;
      ctx.beginPath();
      ctx.moveTo(pad.l, yZero);
      ctx.lineTo(W - pad.r, yZero);
      ctx.stroke();

      barBounds.length = 0;
      const bw = pw / chars.length;
      chars.forEach((c, idx) => {
        const v = metric === "dlog10" ? c.dlog10 : c.energy;
        const x = pad.l + idx * bw;
        const y = v >= 0 ? yOf(v) : yZero;
        const h = Math.abs(yOf(v) - yZero);
        const isSel = c.k === selectedK;
        ctx.fillStyle = charColor(c);
        ctx.globalAlpha = isSel ? 1.0 : 0.82;
        ctx.fillRect(x + 1, y, Math.max(bw - 2, 2), Math.max(h, 1.5));
        ctx.globalAlpha = 1.0;
        if (isSel) {
          ctx.strokeStyle = C.ink;
          ctx.lineWidth = 1.8;
          ctx.strokeRect(x + 0.5, y - 0.5, Math.max(bw - 1, 3), Math.max(h, 2) + 1);
          ctx.lineWidth = 1;
        }
        barBounds.push({ k: c.k, x0: x, x1: x + bw });
      });

      // X ticks
      ctx.fillStyle = C.muted;
      ctx.textAlign = "center";
      for (let k = 5; k <= 55; k += 5) {
        const x = pad.l + (k - 0.5) * bw;
        ctx.fillText(String(k), x, H - 18);
      }
      ctx.fillText("Character frequency k in (Z/113)*  (click any bar)", pad.l + pw / 2, H - 4);
      leftTitle.innerHTML = `<span>${
        metric === "dlog10" ? "Causal Ablation Impact per Character" : "Embedding Energy per Character"
      }</span><span>p = 113 · n = 112 = 2⁴·7</span>`;
    }

    function drawInspector() {
      const c = byK[selectedK];
      const W = 320,
        H = 225;
      const ctx = setupCanvas(clockCanvas, W, H);
      ctx.fillStyle = C.paper;
      ctx.fillRect(0, 0, W, H);

      const clk = data.clocks[String(selectedK)];
      if (clk) {
        // Draw real 2-D Fourier clock in W_E!
        const cx = W / 2,
          cy = H / 2 + 4,
          R = 82;
        ctx.strokeStyle = "#E5E0D4";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.arc(cx, cy, R, 0, Math.PI * 2);
        ctx.stroke();

        // Connect consecutive dlog steps to show winding frequency k
        ctx.strokeStyle = charColor(c);
        ctx.globalAlpha = 0.25;
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        for (let i = 0; i < clk.x.length; i++) {
          const px = cx + clk.x[i] * R;
          const py = cy - clk.y[i] * R;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.closePath();
        ctx.stroke();
        ctx.globalAlpha = 1.0;

        // Points colored along dlog
        for (let i = 0; i < clk.x.length; i++) {
          const px = cx + clk.x[i] * R;
          const py = cy - clk.y[i] * R;
          ctx.fillStyle = charColor(c);
          ctx.beginPath();
          ctx.arc(px, py, 2.8, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.fillStyle = C.muted;
        ctx.font = "10.5px 'JetBrains Mono', monospace";
        ctx.textAlign = "center";
        ctx.fillText(
          `Real W_E projection on χ_${c.k} (order ${c.order})`,
          cx,
          H - 8
        );
        rightTitle.innerHTML = `<span>Learned Clock Polygon: χ_${c.k}</span><span>${c.role}</span>`;
      } else {
        // Show message + ablation context for non-K characters (like stealth k=6!)
        ctx.fillStyle = C.muted;
        ctx.font = "12px 'Inter', sans-serif";
        ctx.textAlign = "center";
        const isStealth6 = c.k === 6;
        ctx.fillStyle = isStealth6 ? C.violet : C.ink;
        ctx.font = "600 14px 'JetBrains Mono', monospace";
        ctx.fillText(
          isStealth6 ? "k = 6 = 2 × 3 (Stealth Doubling Helper)" : `Character χ_${c.k}`,
          W / 2,
          56
        );
        ctx.fillStyle = C.muted;
        ctx.font = "12.5px 'Inter', sans-serif";
        const lines = isStealth6
          ? [
              "Carries only 2.7% of peak W_E energy,",
              "falling below the 5% norm support K.",
              "",
              "Yet ablating χ_6 blows up test loss",
              "by Δ log₁₀ = +2.91 (~800× worse)!",
              "It quietly cancels ReLU's 2×3 harmonic.",
            ]
          : [
              `Order in (Z/113)*: ${c.order}`,
              `Status: ${c.cls}`,
              "",
              "Click k = 3, 10, 20, or 51 to inspect",
              "a real learned 2-D clock polygon in W_E.",
            ];
        lines.forEach((ln, idx) => ctx.fillText(ln, W / 2, 92 + idx * 19));
        rightTitle.innerHTML = `<span>Character χ_${c.k} Inspector</span><span>${c.cls}</span>`;
      }

      const roleText =
        c.role === "helper"
          ? `2× helper of k=${c.helper_of}`
          : c.k === 6
          ? "stealth 2×3"
          : c.role;
      inspectorStats.innerHTML = "";
      [
        ["Order", String(c.order)],
        ["Role", roleText],
        ["Δ log₁₀ loss", `${c.dlog10 >= 0 ? "+" : ""}${c.dlog10.toFixed(2)}`],
        ["W_E energy", c.energy.toFixed(2)],
      ].forEach(([lbl, val]) => {
        inspectorStats.appendChild(
          el("div", { class: "viz-stat" }, [
            el("div", { class: "viz-stat-label", text: lbl }),
            el("div", { class: "viz-stat-val", text: val }),
          ])
        );
      });
    }

    function drawAll() {
      drawBars();
      drawInspector();
    }

    barCanvas.addEventListener("click", (e) => {
      const rect = barCanvas.getBoundingClientRect();
      const x = ((e.clientX - rect.left) / rect.width) * 540;
      const hit = barBounds.find((b) => x >= b.x0 && x <= b.x1);
      if (hit) {
        selectedK = hit.k;
        updatePills();
        drawAll();
      }
    });

    drawAll();
  }

  // =========================================================================
  // 2A. VORONOI BRIDGE: 1/23 QUANTIZATION + SWEEP + W_U SPECTRUM (Note 02)
  // =========================================================================

  function renderVoronoiBridge(stage, data) {
    let tab = "slots"; // "slots" | "sweep" | "wu"
    let selSlotIdx = 0; // default Slot 46: [5, 9, 13]
    const slots = data.hero.voronoi_slots;

    const controls = el("div", { class: "viz-controls" });
    const tabs = el("div", { class: "viz-tabs" });
    const tabBtns = {};
    [
      ["slots", "15 Quantized 1/23 Cells + k=6 Clock"],
      ["sweep", "18-Run Sweep & Grokking Cliff"],
      ["wu", "W_U Additive vs. Multiplicative"],
    ].forEach(([id, label]) => {
      const b = el("button", {
        class: `viz-tab ${id === tab ? "is-active" : ""}`,
        text: label,
        onClick: () => {
          tab = id;
          Object.entries(tabBtns).forEach(([k, btn]) =>
            btn.classList.toggle("is-active", k === tab)
          );
          renderTab();
        },
      });
      tabBtns[id] = b;
      tabs.appendChild(b);
    });
    controls.appendChild(tabs);

    const body = el("div");
    stage.innerHTML = "";
    stage.append(controls, body);

    function renderTab() {
      body.innerHTML = "";
      if (tab === "slots") renderSlotsTab();
      else if (tab === "sweep") renderSweepTab();
      else renderWuTab();
    }

    function renderSlotsTab() {
      const leftPanel = el("div", { class: "viz-panel" });
      const leftTitle = el("div", {
        class: "viz-panel-title",
        html: "<span>Active Voronoi Slots at '=' (15 of 64)</span><span>Click any bar</span>",
      });
      const barCanvas = el("canvas", { class: "viz-canvas" });
      leftPanel.append(leftTitle, barCanvas);

      const rightPanel = el("div", { class: "viz-panel" });
      const rightTitle = el("div", { class: "viz-panel-title" });
      const clkCanvas = el("canvas", { class: "viz-canvas" });
      const readout = el("div", { class: "viz-metrics-strip" });
      rightPanel.append(rightTitle, clkCanvas, readout);

      body.appendChild(el("div", { class: "viz-split" }, [leftPanel, rightPanel]));

      const bounds = [];
      function draw() {
        // Left: 1/23 quantized bars
        const W = 520,
          H = 265;
        const ctx = setupCanvas(barCanvas, W, H);
        ctx.fillStyle = C.paper;
        ctx.fillRect(0, 0, W, H);

        const pad = { l: 44, r: 16, t: 18, b: 36 };
        const pw = W - pad.l - pad.r;
        const ph = H - pad.t - pad.b;
        const maxM = 3.35;
        const yOf = (m) => pad.t + ph * (1 - m / maxM);

        // Reference dashed lines at 1/23, 2/23, 3/23
        ctx.font = "10.5px 'JetBrains Mono', monospace";
        [1, 2, 3].forEach((m) => {
          const y = yOf(m);
          ctx.save();
          ctx.setLineDash([4, 3]);
          ctx.strokeStyle = C.teal;
          ctx.globalAlpha = 0.55;
          ctx.beginPath();
          ctx.moveTo(pad.l, y);
          ctx.lineTo(W - pad.r, y);
          ctx.stroke();
          ctx.restore();
          ctx.fillStyle = C.teal;
          ctx.textAlign = "right";
          ctx.fillText(`${m}/23`, pad.l - 6, y + 3.5);
        });

        ctx.strokeStyle = C.axis;
        ctx.beginPath();
        ctx.moveTo(pad.l, yOf(0));
        ctx.lineTo(W - pad.r, yOf(0));
        ctx.stroke();

        bounds.length = 0;
        const step = pw / slots.length;
        slots.forEach((s, i) => {
          const x = pad.l + i * step + 4;
          const bw = step - 8;
          const y = yOf(s.mult_23);
          const h = yOf(0) - y;
          const isSel = i === selSlotIdx;
          ctx.fillStyle = isSel ? C.teal : s.mult_23 >= 2.5 ? C.amber : "#C96A1B";
          ctx.globalAlpha = isSel ? 1.0 : 0.8;
          ctx.fillRect(x, y, bw, h);
          ctx.globalAlpha = 1.0;
          if (isSel) {
            ctx.strokeStyle = C.ink;
            ctx.lineWidth = 1.8;
            ctx.strokeRect(x - 0.5, y - 0.5, bw + 1, h + 1);
            ctx.lineWidth = 1;
          }
          ctx.fillStyle = C.muted;
          ctx.textAlign = "center";
          ctx.font = "9.5px 'JetBrains Mono', monospace";
          ctx.fillText(`#${s.slot}`, x + bw / 2, H - 18);
          bounds.push({ idx: i, x0: pad.l + i * step, x1: pad.l + (i + 1) * step });
        });
        ctx.fillStyle = C.muted;
        ctx.font = "10.5px 'JetBrains Mono', monospace";
        ctx.textAlign = "center";
        ctx.fillText("1×(3/23) + 6×(2/23) + 8×(1/23) = 23/23 · 100.0% purity", pad.l + pw / 2, H - 4);

        // Right: k=6 additive clock circle showing owned_c are contiguous neighbors!
        const s = slots[selSlotIdx];
        const CW = 320,
          CH = 215;
        const cctx = setupCanvas(clkCanvas, CW, CH);
        cctx.fillStyle = C.paper;
        cctx.fillRect(0, 0, CW, CH);

        const cx = CW / 2,
          cy = CH / 2 + 4,
          R = 78;
        cctx.strokeStyle = "#E4DFD4";
        cctx.lineWidth = 1.2;
        cctx.beginPath();
        cctx.arc(cx, cy, R, 0, Math.PI * 2);
        cctx.stroke();

        const ownedSet = new Set(s.owned_c);
        // On the k=6 clock, angle of c is 2*pi*(6*c mod 23)/23 -> adjacent ticks differ by Δc = 4!
        const pts = [];
        for (let tick = 0; tick < 23; tick++) {
          const cVal = (tick * 4) % 23; // since 6*4 = 1 mod 23
          const ang = (2 * Math.PI * tick) / 23 - Math.PI / 2;
          pts.push({
            tick,
            cVal,
            x: cx + R * Math.cos(ang),
            y: cy + R * Math.sin(ang),
            lx: cx + (R + 15) * Math.cos(ang),
            ly: cy + (R + 15) * Math.sin(ang),
          });
        }

        // Highlight contiguous arc connecting owned residues
        const ownedPts = pts.filter((p) => ownedSet.has(p.cVal));
        if (ownedPts.length > 1) {
          cctx.strokeStyle = C.teal;
          cctx.lineWidth = 4.5;
          cctx.globalAlpha = 0.35;
          cctx.beginPath();
          ownedPts.forEach((p, idx) => {
            if (idx === 0) cctx.moveTo(p.x, p.y);
            else cctx.lineTo(p.x, p.y);
          });
          cctx.stroke();
          cctx.globalAlpha = 1.0;
        }

        pts.forEach((p) => {
          const hit = ownedSet.has(p.cVal);
          cctx.fillStyle = hit ? C.teal : "#CBC4B5";
          cctx.beginPath();
          cctx.arc(p.x, p.y, hit ? 5.2 : 2.6, 0, Math.PI * 2);
          cctx.fill();
          cctx.fillStyle = hit ? C.ink : C.faint;
          cctx.font = hit
            ? "600 10.5px 'JetBrains Mono', monospace"
            : "9px 'JetBrains Mono', monospace";
          cctx.textAlign = "center";
          cctx.textBaseline = "middle";
          cctx.fillText(String(p.cVal), p.lx, p.ly);
        });
        cctx.textBaseline = "alphabetic";
        cctx.fillStyle = C.muted;
        cctx.font = "10px 'JetBrains Mono', monospace";
        cctx.textAlign = "center";
        cctx.fillText("Dominant k=6 clock (adjacent = +4 mod 23)", cx, CH - 5);

        rightTitle.innerHTML = `<span>Slot #${s.slot} on k=6 Clock</span><span>${Math.round(
          s.mult_23
        )}/23 share</span>`;

        readout.innerHTML = "";
        [
          ["Owned c", `{${s.owned_c.join(", ")}}`],
          ["Purity", `${(s.purity_c * 100).toFixed(1)}%`],
          ["Step Δc", s.owned_c.length > 1 ? "+4 ≡ 6⁻¹" : "singleton"],
        ].forEach(([lbl, val]) => {
          readout.appendChild(
            el("div", { class: "viz-stat" }, [
              el("div", { class: "viz-stat-label", text: lbl }),
              el("div", { class: "viz-stat-val", text: val }),
            ])
          );
        });
      }

      barCanvas.addEventListener("click", (e) => {
        const rect = barCanvas.getBoundingClientRect();
        const x = ((e.clientX - rect.left) / rect.width) * 520;
        const hit = bounds.find((b) => x >= b.x0 && x <= b.x1);
        if (hit) {
          selSlotIdx = hit.idx;
          draw();
        }
      });
      draw();
    }

    function renderSweepTab() {
      const leftPanel = el("div", { class: "viz-panel" });
      leftPanel.appendChild(
        el("div", {
          class: "viz-panel-title",
          html: "<span>18 Runs: Test Accuracy by Slot Budget M</span><span>3 seeds each</span>",
        })
      );
      const swCanvas = el("canvas", { class: "viz-canvas" });
      leftPanel.appendChild(swCanvas);

      const rightPanel = el("div", { class: "viz-panel" });
      rightPanel.appendChild(
        el("div", {
          class: "viz-panel-title",
          html: "<span>Grokking Curve (M=64, seed 3)</span><span>99.54% total acc</span>",
        })
      );
      const lcCanvas = el("canvas", { class: "viz-canvas" });
      rightPanel.appendChild(lcCanvas);
      body.appendChild(el("div", { class: "viz-split-even" }, [leftPanel, rightPanel]));

      // Left: scatter / strip of test_acc across M groups
      const W = 420,
        H = 240;
      const ctx = setupCanvas(swCanvas, W, H);
      ctx.fillStyle = C.paper;
      ctx.fillRect(0, 0, W, H);
      const groups = [0, 4, 8, 16, 23, 64];
      const pad = { l: 44, r: 16, t: 18, b: 36 };
      const pw = W - pad.l - pad.r,
        ph = H - pad.t - pad.b;

      ctx.strokeStyle = "#EAE5DA";
      ctx.font = "10px 'JetBrains Mono', monospace";
      ctx.fillStyle = C.muted;
      ctx.textAlign = "right";
      [0, 0.25, 0.5, 0.75, 1.0].forEach((v) => {
        const y = pad.t + ph * (1 - v);
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(W - pad.r, y);
        ctx.stroke();
        ctx.fillText(`${Math.round(v * 100)}%`, pad.l - 6, y + 3.5);
      });

      groups.forEach((m, gi) => {
        const cx = pad.l + ((gi + 0.5) * pw) / groups.length;
        const rows = data.runs.filter((r) => r.n_slots === m);
        rows.forEach((r, si) => {
          const x = cx + (si - 1) * 10;
          const y = pad.t + ph * (1 - r.test_acc);
          ctx.fillStyle = r.status === "grokked" ? C.teal : m === 0 ? C.crimson : C.amber;
          ctx.beginPath();
          ctx.arc(x, y, r.status === "grokked" ? 6 : 4.5, 0, Math.PI * 2);
          ctx.fill();
          if (r.status === "grokked") {
            ctx.fillStyle = C.teal;
            ctx.textAlign = "right";
            ctx.fillText("M=64 s3 (99.4% test)", x - 10, y + 3);
          }
        });
        ctx.fillStyle = C.muted;
        ctx.textAlign = "center";
        ctx.fillText(m === 0 ? "None" : `M=${m}`, cx, H - 16);
      });
      ctx.fillText("Bridge slot count M (held-out test accuracy)", pad.l + pw / 2, H - 3);

      // Right: loss curve
      const lctx = setupCanvas(lcCanvas, W, H);
      lctx.fillStyle = C.paper;
      lctx.fillRect(0, 0, W, H);
      const lc = data.hero.loss_curve;
      const maxL = Math.max(...lc.test, 4.0) * 1.05;
      const maxE = lc.epochs[lc.epochs.length - 1];
      const xOf = (ep) => pad.l + (ep / maxE) * pw;
      const yOfL = (v) => pad.t + ph * (1 - Math.min(v, maxL) / maxL);

      lctx.strokeStyle = "#EAE5DA";
      lctx.font = "10px 'JetBrains Mono', monospace";
      lctx.fillStyle = C.muted;
      lctx.textAlign = "right";
      [0, 1, 2, 3, 4].forEach((v) => {
        const y = yOfL(v);
        lctx.beginPath();
        lctx.moveTo(pad.l, y);
        lctx.lineTo(W - pad.r, y);
        lctx.stroke();
        lctx.fillText(String(v), pad.l - 6, y + 3.5);
      });

      // Vertical markers for mem & cliff
      [
        [lc.memorized_epoch, C.amber, "mem 10.7k"],
        [lc.cliff_epoch, C.teal, "cliff 12.2k"],
      ].forEach(([ep, col, lbl]) => {
        const x = xOf(ep);
        lctx.save();
        lctx.setLineDash([3, 3]);
        lctx.strokeStyle = col;
        lctx.beginPath();
        lctx.moveTo(x, pad.t);
        lctx.lineTo(x, pad.t + ph);
        lctx.stroke();
        lctx.restore();
        lctx.fillStyle = col;
        lctx.textAlign = ep > 11500 ? "left" : "right";
        lctx.fillText(lbl, ep > 11500 ? x + 4 : x - 4, pad.t + 12);
      });

      // Plot train & test curves
      [
        [lc.train, C.teal, 1.7],
        [lc.test, C.crimson, 1.9],
      ].forEach(([arr, col, lw]) => {
        lctx.strokeStyle = col;
        lctx.lineWidth = lw;
        lctx.beginPath();
        arr.forEach((v, idx) => {
          const x = xOf(lc.epochs[idx]);
          const y = yOfL(v);
          if (idx === 0) lctx.moveTo(x, y);
          else lctx.lineTo(x, y);
        });
        lctx.stroke();
      });
      lctx.lineWidth = 1;
      lctx.fillStyle = C.muted;
      lctx.textAlign = "center";
      [0, 5000, 10000, 15000].forEach((ep) => {
        lctx.fillText(`${ep / 1000}k`, xOf(ep), H - 16);
      });
      lctx.fillText("Step (teal = train loss, crimson = test loss)", pad.l + pw / 2, H - 3);
    }

    function renderWuTab() {
      const wu = data.hero.wu_spectrum;
      const panel = el("div", { class: "viz-panel" });
      panel.appendChild(
        el("div", {
          class: "viz-panel-title",
          html: `<span>Unembedding W_U Energy Share: Additive Z/23 vs. Multiplicative (Z/23)*</span><span>Top additive k=6: ${pct(
            wu.add_top1_share
          )} · Top-3: ${pct(wu.add_top3_share)}</span>`,
        })
      );
      const canvas = el("canvas", { class: "viz-canvas" });
      panel.appendChild(canvas);
      body.appendChild(panel);

      const W = 820,
        H = 240;
      const ctx = setupCanvas(canvas, W, H);
      ctx.fillStyle = C.paper;
      ctx.fillRect(0, 0, W, H);
      const pad = { l: 48, r: 20, t: 18, b: 38 };
      const pw = W - pad.l - pad.r,
        ph = H - pad.t - pad.b;
      const maxV = 0.82;
      const yOf = (v) => pad.t + ph * (1 - v / maxV);

      ctx.strokeStyle = "#EAE5DA";
      ctx.font = "10.5px 'JetBrains Mono', monospace";
      ctx.fillStyle = C.muted;
      ctx.textAlign = "right";
      [0, 0.2, 0.4, 0.6, 0.8].forEach((v) => {
        const y = yOf(v);
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(W - pad.r, y);
        ctx.stroke();
        ctx.fillText(`${Math.round(v * 100)}%`, pad.l - 6, y + 3.5);
      });

      const n = wu.add_k.length;
      const gStep = pw / n;
      for (let i = 0; i < n; i++) {
        const gx = pad.l + i * gStep;
        const bw = gStep * 0.34;
        const yA = yOf(wu.add_energy_share[i]);
        const yM = yOf(wu.mul_energy_share[i]);
        ctx.fillStyle = C.teal;
        ctx.fillRect(gx + gStep * 0.14, yA, bw, yOf(0) - yA);
        ctx.fillStyle = C.amber;
        ctx.fillRect(gx + gStep * 0.52, yM, bw, yOf(0) - yM);
        ctx.fillStyle = i === 5 ? C.teal : C.muted;
        ctx.textAlign = "center";
        ctx.fillText(`k=${wu.add_k[i]}`, gx + gStep / 2, H - 18);
      }
      ctx.fillStyle = C.muted;
      ctx.fillText(
        "Teal = Additive Z/23 Fourier share (k=6 dominates at 74.4%) · Amber = Multiplicative (Z/23)* share (flat)",
        pad.l + pw / 2,
        H - 4
      );
    }

    renderTab();
  }

  // =========================================================================
  // 2B. SPATIAL DEMULTIPLEXING ACROSS SEQUENCE LANES (Note 02)
  // =========================================================================

  function renderFmaLanes(stage, data) {
    let selPos = 2; // Start on pos 2 (c) to highlight the dramatic 100% -> 5.8% wipe!
    const lanes = data.hero.lanes;

    const controls = el("div", { class: "viz-controls" });
    const pills = el("div", { class: "viz-pills" });
    const pillEls = [];
    lanes.forEach((ln, idx) => {
      const btn = el("button", {
        class: `viz-pill ${idx === selPos ? "is-active" : ""}`,
        text: ln.label,
        onClick: () => {
          selPos = idx;
          pillEls.forEach((b, i) => b.classList.toggle("is-active", i === selPos));
          draw();
        },
      });
      pillEls.push(btn);
      pills.appendChild(btn);
    });
    const noteBadge = el("span", {
      style: `font-family:var(--font-mono);font-size:11.5px;color:${C.teal};font-weight:600;`,
      text: `Combined pos1+pos2 post-bridge a·b decode: ${pct(data.hero.ab_pos12_post_acc)}`,
    });
    controls.append(pills, noteBadge);

    const panel = el("div", { class: "viz-panel" });
    const title = el("div", { class: "viz-panel-title" });
    const canvas = el("canvas", { class: "viz-canvas" });
    const strip = el("div", { class: "viz-metrics-strip" });
    panel.append(title, canvas, strip);

    stage.innerHTML = "";
    stage.append(controls, panel);

    function draw() {
      const ln = lanes[selPos];
      const W = 820,
        H = 230;
      const ctx = setupCanvas(canvas, W, H);
      ctx.fillStyle = C.paper;
      ctx.fillRect(0, 0, W, H);

      const keys = ["a", "b", "c", "ab", "abc"];
      const labels = ["a", "b", "c", "a · b (mod 23)", "a · b + c (mod 23)"];
      const pad = { l: 48, r: 20, t: 18, b: 40 };
      const pw = W - pad.l - pad.r,
        ph = H - pad.t - pad.b;
      const yOf = (v) => pad.t + ph * (1 - v);

      ctx.strokeStyle = "#EAE5DA";
      ctx.font = "10.5px 'JetBrains Mono', monospace";
      ctx.fillStyle = C.muted;
      ctx.textAlign = "right";
      [0, 0.25, 0.5, 0.75, 1.0].forEach((v) => {
        const y = yOf(v);
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(W - pad.r, y);
        ctx.stroke();
        ctx.fillText(`${Math.round(v * 100)}%`, pad.l - 6, y + 3.5);
      });

      // Chance line 1/23
      const yc = yOf(1 / 23);
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = C.faint;
      ctx.beginPath();
      ctx.moveTo(pad.l, yc);
      ctx.lineTo(W - pad.r, yc);
      ctx.stroke();
      ctx.restore();

      const gStep = pw / keys.length;
      keys.forEach((k, i) => {
        const gx = pad.l + i * gStep;
        const bw = gStep * 0.28;
        const vPre = ln.pre_bridge[k];
        const vPost = ln.post_bridge[k];
        const yPre = yOf(vPre),
          yPost = yOf(vPost);

        ctx.fillStyle = "#B8B0A0";
        ctx.fillRect(gx + gStep * 0.18, yPre, bw, yOf(0) - yPre);
        ctx.fillStyle =
          (selPos === 2 && k === "c")
            ? C.crimson
            : (selPos === 3 && k === "c") || (selPos === 0 && k === "a")
            ? C.teal
            : C.amber;
        ctx.fillRect(gx + gStep * 0.52, yPost, bw, yOf(0) - yPost);

        ctx.fillStyle = C.ink;
        ctx.textAlign = "center";
        ctx.font = "10px 'JetBrains Mono', monospace";
        ctx.fillText(`${Math.round(vPre * 100)}%`, gx + gStep * 0.18 + bw / 2, yPre - 4);
        ctx.fillText(`${Math.round(vPost * 100)}%`, gx + gStep * 0.52 + bw / 2, yPost - 4);
        ctx.fillStyle = C.muted;
        ctx.fillText(labels[i], gx + gStep / 2, H - 18);
      });
      ctx.fillStyle = C.muted;
      ctx.textAlign = "center";
      ctx.fillText(
        "Stone bar = Linear probe BEFORE bridge · Colored bar = Linear probe AFTER bridge (dashed = 4.3% chance)",
        pad.l + pw / 2,
        H - 4
      );

      title.innerHTML = `<span>Linear Decodability at ${ln.label}</span><span>${
        ln.active_slots
      } active slots · norm entropy ${ln.norm_entropy.toFixed(2)}</span>`;

      strip.innerHTML = "";
      [
        ["Slot NMI (a)", ln.slot_nmi.a.toFixed(3)],
        ["Slot NMI (b)", ln.slot_nmi.b.toFixed(3)],
        ["Slot NMI (c)", ln.slot_nmi.c.toFixed(3)],
        ["Slot NMI (a·b)", ln.slot_nmi.ab.toFixed(3)],
      ].forEach(([lbl, val]) => {
        strip.appendChild(
          el("div", { class: "viz-stat" }, [
            el("div", { class: "viz-stat-label", text: lbl }),
            el("div", { class: "viz-stat-val", text: val }),
          ])
        );
      });
    }

    draw();
  }

  // =========================================================================
  // 3A. INTERACTIVE 3-D VERNIER CORKSCREW (Note 03)
  // =========================================================================

  function renderVernier3D(stage, data) {
    let modelKey = "var_add_L1_s1";
    let yaw = 0.62,
      pitch = 0.34;
    let flatten = 0.0; // 0 = full 3-D corkscrew, 1 = flattened 2-D ring
    let spinning = true;
    let hovered = -1;
    let dragging = false,
      lastX = 0,
      lastY = 0;

    const holdoutSet = new Set(data.holdout_primes);
    const modelMeta = [
      ["var_add_L1_s1", "var_add L=1 (96.3% unseen)"],
      ["var_add_L2_s1", "var_add L=2 (99.0% ±1)"],
      ["var_mul_L1_s1", "var_mul L=1 (mod-6 RNS)"],
      ["var_mul_L2_s1", "var_mul L=2 (mod-6 RNS)"],
    ];

    const controls = el("div", { class: "viz-controls" });
    const pills = el("div", { class: "viz-pills" });
    const pillEls = {};
    modelMeta.forEach(([k, label]) => {
      const btn = el("button", {
        class: `viz-pill ${k.startsWith("var_mul") ? "is-amber" : ""} ${
          k === modelKey ? "is-active" : ""
        }`,
        text: label,
        onClick: () => {
          modelKey = k;
          Object.entries(pillEls).forEach(([id, b]) =>
            b.classList.toggle("is-active", id === modelKey)
          );
          updateStats();
          draw();
        },
      });
      pillEls[k] = btn;
      pills.appendChild(btn);
    });

    const rightCtrls = el("div", { class: "viz-slider-row" });
    const flatLabel = el("span", { text: "Flatten Corkscrew: 0%" });
    const slider = el("input", {
      type: "range",
      min: "0",
      max: "100",
      value: "0",
      onInput: (e) => {
        flatten = Number(e.target.value) / 100;
        flatLabel.textContent = `Flatten Corkscrew: ${Math.round(flatten * 100)}%`;
        draw();
      },
    });
    const spinBtn = el("button", {
      class: "viz-pill is-active",
      text: "Pause Spin",
      onClick: () => {
        spinning = !spinning;
        spinBtn.textContent = spinning ? "Pause Spin" : "Auto-Spin";
        spinBtn.classList.toggle("is-active", spinning);
      },
    });
    rightCtrls.append(flatLabel, slider, spinBtn);
    controls.append(pills, rightCtrls);

    const panel = el("div", { class: "viz-panel" });
    const title = el("div", { class: "viz-panel-title" });
    const canvas = el("canvas", { class: "viz-canvas is-draggable" });
    const stats = el("div", { class: "viz-metrics-strip" });
    panel.append(title, canvas, stats);

    stage.innerHTML = "";
    stage.append(controls, panel);

    let screenPts = [];

    function updateStats() {
      const m = data.featured[modelKey];
      title.innerHTML = `<span>Real W_E Embedding Manifold (tokens 0..${
        m.n_values - 1
      }) — drag to rotate</span><span>${
        hovered >= 0
          ? `Token x = ${hovered} · mod 6 = ${hovered % 6} · off-helix norm = ${m.off_plane_norm[
              hovered
            ].toFixed(2)}`
          : "Amber nodes = unseen holdout primes {11, 17, 23, 29}"
      }</span>`;

      stats.innerHTML = "";
      [
        ["Dominant Period T*", m.dominant_period.toFixed(2)],
        ["3-D Helix R²", pct(m.helix_r2)],
        ["Effective Rank", m.effective_rank.toFixed(2)],
        ["Top RNS Mod", m.top_rns_modulus ? `mod ${m.top_rns_modulus}` : "none"],
        ["Unseen Exact", pct(m.holdout_acc)],
        ["Unseen ±1", pct(m.holdout_within_1)],
      ].forEach(([lbl, val]) => {
        stats.appendChild(
          el("div", { class: "viz-stat" }, [
            el("div", { class: "viz-stat-label", text: lbl }),
            el("div", { class: "viz-stat-val", text: val }),
          ])
        );
      });
    }

    function project(x, y, z, W, H) {
      const cy = Math.cos(yaw),
        sy = Math.sin(yaw);
      const cp = Math.cos(pitch),
        sp = Math.sin(pitch);
      const x1 = x * cy - y * sy;
      const y1 = x * sy + y * cy;
      const y2 = y1 * cp - z * sp;
      const z2 = y1 * sp + z * cp;
      const dist = 3.2;
      const persp = dist / (dist - y2 * 0.55);
      const scale = Math.min(W, H) * 0.36;
      return {
        sx: W / 2 + x1 * scale * persp,
        sy: H / 2 - z2 * scale * persp,
        depth: y2,
      };
    }

    function draw() {
      const m = data.featured[modelKey];
      const W = 820,
        H = 340;
      const ctx = setupCanvas(canvas, W, H);
      ctx.fillStyle = C.paper;
      ctx.fillRect(0, 0, W, H);

      // Draw faint central spine axis when not fully flattened
      const zScale = 1 - flatten;
      if (zScale > 0.05) {
        const a0 = project(0, 0, -0.95 * zScale, W, H);
        const a1 = project(0, 0, 0.95 * zScale, W, H);
        ctx.save();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = "#D4CEC2";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(a0.sx, a0.sy);
        ctx.lineTo(a1.sx, a1.sy);
        ctx.stroke();
        ctx.restore();
      }

      // Draw faint base reference ring
      ctx.strokeStyle = "#E7E2D6";
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let i = 0; i <= 64; i++) {
        const a = (2 * Math.PI * i) / 64;
        const p = project(0.72 * Math.cos(a), 0.72 * Math.sin(a), -0.68 * zScale, W, H);
        if (i === 0) ctx.moveTo(p.sx, p.sy);
        else ctx.lineTo(p.sx, p.sy);
      }
      ctx.stroke();

      const coords = m.coords_3d;
      screenPts = coords.map((pt, idx) => {
        const p = project(pt[0], pt[1], pt[2] * zScale, W, H);
        return { idx, ...p };
      });

      // Connect consecutive integers x -> x + 1
      ctx.strokeStyle = m.task === "var_add" ? C.teal : C.amber;
      ctx.globalAlpha = m.task === "var_add" ? 0.55 : 0.24;
      ctx.lineWidth = m.task === "var_add" ? 2.0 : 1.1;
      ctx.beginPath();
      screenPts.forEach((p, i) => {
        if (i === 0) ctx.moveTo(p.sx, p.sy);
        else ctx.lineTo(p.sx, p.sy);
      });
      ctx.stroke();
      ctx.globalAlpha = 1.0;

      // Sort back-to-front by depth for clean 3-D occlusion
      const sorted = [...screenPts].sort((a, b) => a.depth - b.depth);
      const rnsPalette = [C.crimson, C.violet, C.teal, C.amber, "#0369A1", "#4D7C0F"];

      sorted.forEach((p) => {
        const isHold = holdoutSet.has(p.idx);
        const isHov = p.idx === hovered;
        const rad = isHov ? 7.5 : isHold ? 5.8 : 4.2;
        if (m.task === "var_mul") {
          ctx.fillStyle = rnsPalette[p.idx % 6];
        } else {
          ctx.fillStyle = isHold ? C.amber : C.teal;
        }
        ctx.beginPath();
        ctx.arc(p.sx, p.sy, rad, 0, Math.PI * 2);
        ctx.fill();
        if (isHold || isHov || p.idx === 0 || p.idx === 1) {
          ctx.strokeStyle = "#FFFFFF";
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
        if (isHold || isHov || p.idx % 5 === 0 || p.idx === 1) {
          ctx.fillStyle = isHold || isHov ? C.ink : C.muted;
          ctx.font =
            isHold || isHov
              ? "600 10.5px 'JetBrains Mono', monospace"
              : "9.5px 'JetBrains Mono', monospace";
          ctx.textAlign = "left";
          ctx.fillText(String(p.idx), p.sx + rad + 3, p.sy + 3.5);
        }
      });

      // Subtle mode note in bottom left
      ctx.fillStyle = C.muted;
      ctx.font = "10.5px 'JetBrains Mono', monospace";
      ctx.textAlign = "left";
      ctx.fillText(
        m.task === "var_mul"
          ? "Nodes colored by x mod 6 (notice x=0 and x=1 outliers)"
          : "Teal = seen integers · Amber = 100% held-out primes (11, 17, 23, 29)",
        12,
        H - 10
      );
    }

    canvas.addEventListener("pointerdown", (e) => {
      dragging = true;
      spinning = false;
      spinBtn.textContent = "Auto-Spin";
      spinBtn.classList.remove("is-active");
      lastX = e.clientX;
      lastY = e.clientY;
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener("pointermove", (e) => {
      const rect = canvas.getBoundingClientRect();
      if (dragging) {
        yaw += (e.clientX - lastX) * 0.011;
        pitch = Math.max(-1.4, Math.min(1.4, pitch + (e.clientY - lastY) * 0.011));
        lastX = e.clientX;
        lastY = e.clientY;
        draw();
        return;
      }
      const mx = ((e.clientX - rect.left) / rect.width) * 820;
      const my = ((e.clientY - rect.top) / rect.height) * 340;
      let best = -1,
        bestD = 18;
      screenPts.forEach((p) => {
        const d = Math.hypot(p.sx - mx, p.sy - my);
        if (d < bestD) {
          bestD = d;
          best = p.idx;
        }
      });
      if (best !== hovered) {
        hovered = best;
        updateStats();
        draw();
      }
    });
    canvas.addEventListener("pointerup", () => (dragging = false));

    function tick() {
      if (spinning && !dragging) {
        yaw += 0.0055;
        draw();
      }
      requestAnimationFrame(tick);
    }

    updateStats();
    draw();
    requestAnimationFrame(tick);
  }

  // =========================================================================
  // 3B. VAR_ADD VS VAR_MUL GEOMETRIC & ZERO-SHOT COMPARISON (Note 03)
  // =========================================================================

  function renderVarmodCompare(stage, data) {
    let tab = "rns"; // "rns" | "acc" | "spec"
    let accMetric = "exact"; // "exact" | "within1"
    const addM = data.featured.var_add_L1_s1;
    const mulM = data.featured.var_mul_L2_s1;

    const controls = el("div", { class: "viz-controls" });
    const tabs = el("div", { class: "viz-tabs" });
    const tabBtns = {};
    [
      ["rns", "Spontaneous RNS (mod 2..7)"],
      ["acc", "Zero-Shot Accuracy (m = 5..35)"],
      ["spec", "Period Spectrum & Off-Helix Spikes"],
    ].forEach(([id, label]) => {
      const b = el("button", {
        class: `viz-tab ${id === tab ? "is-active" : ""}`,
        text: label,
        onClick: () => {
          tab = id;
          Object.entries(tabBtns).forEach(([k, btn]) =>
            btn.classList.toggle("is-active", k === tab)
          );
          renderTab();
        },
      });
      tabBtns[id] = b;
      tabs.appendChild(b);
    });
    controls.appendChild(tabs);

    const body = el("div");
    stage.innerHTML = "";
    stage.append(controls, body);

    function renderTab() {
      body.innerHTML = "";
      if (tab === "rns") renderRns();
      else if (tab === "acc") renderAcc();
      else renderSpec();
    }

    function renderRns() {
      const panel = el("div", { class: "viz-panel" });
      panel.appendChild(
        el("div", {
          class: "viz-panel-title",
          html: "<span>Small-Modulus ANOVA R² vs. Random-Embedding Null</span><span>6/6 var_mul runs peak at mod 6 (2×3 CRT)</span>",
        })
      );
      const canvas = el("canvas", { class: "viz-canvas" });
      panel.appendChild(canvas);
      body.appendChild(panel);

      const W = 820,
        H = 250;
      const ctx = setupCanvas(canvas, W, H);
      ctx.fillStyle = C.paper;
      ctx.fillRect(0, 0, W, H);
      const pad = { l: 50, r: 24, t: 20, b: 42 };
      const pw = W - pad.l - pad.r,
        ph = H - pad.t - pad.b;
      const maxV = 0.34;
      const yOf = (v) => pad.t + ph * (1 - v / maxV);

      ctx.strokeStyle = "#EAE5DA";
      ctx.font = "10.5px 'JetBrains Mono', monospace";
      ctx.fillStyle = C.muted;
      ctx.textAlign = "right";
      [0, 0.1, 0.2, 0.3].forEach((v) => {
        const y = yOf(v);
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(W - pad.r, y);
        ctx.stroke();
        ctx.fillText(v.toFixed(2), pad.l - 6, y + 3.5);
      });

      const mods = addM.rns_moduli;
      const step = pw / mods.length;
      const nullPts = [];
      mods.forEach((m, i) => {
        const gx = pad.l + i * step;
        const bw = step * 0.28;
        const yAdd = yOf(addM.rns_r2[i]);
        const yMul = yOf(mulM.rns_r2[i]);
        ctx.fillStyle = C.teal;
        ctx.fillRect(gx + step * 0.18, yAdd, bw, yOf(0) - yAdd);
        ctx.fillStyle = m === 6 ? C.amber : "#D47A2A";
        ctx.fillRect(gx + step * 0.52, yMul, bw, yOf(0) - yMul);
        nullPts.push({ x: gx + step / 2, y: yOf(addM.rns_null[i]) });

        ctx.fillStyle = m === 6 ? C.amber : C.muted;
        ctx.textAlign = "center";
        ctx.font = m === 6 ? "600 11px 'JetBrains Mono', monospace" : "10.5px 'JetBrains Mono', monospace";
        ctx.fillText(`mod ${m}`, gx + step / 2, H - 20);
      });

      // Null line
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = C.crimson;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      nullPts.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
      ctx.stroke();
      ctx.restore();
      nullPts.forEach((p) => {
        ctx.fillStyle = C.crimson;
        ctx.beginPath();
        ctx.arc(p.x, p.y, 3.5, 0, Math.PI * 2);
        ctx.fill();
      });

      ctx.fillStyle = C.muted;
      ctx.font = "10.5px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillText(
        "Teal = var_add (below null!) · Amber = var_mul (strong mod-6 peak) · Dashed crimson = random null (m−1)/(V−1)",
        pad.l + pw / 2,
        H - 5
      );
    }

    function renderAcc() {
      const subBar = el("div", { class: "viz-pills", style: "margin-bottom:10px;" });
      const bExact = el("button", {
        class: `viz-pill ${accMetric === "exact" ? "is-active" : ""}`,
        text: "Exact Accuracy",
        onClick: () => {
          accMetric = "exact";
          renderTab();
        },
      });
      const bW1 = el("button", {
        class: `viz-pill ${accMetric === "within1" ? "is-active" : ""}`,
        text: "Within ±1 (modular)",
        onClick: () => {
          accMetric = "within1";
          renderTab();
        },
      });
      subBar.append(bExact, bW1);

      const panel = el("div", { class: "viz-panel" });
      panel.append(
        el("div", {
          class: "viz-panel-title",
          html: "<span>Per-Modulus Test Accuracy (m = 5..35)</span><span>Amber = 100% unseen holdout primes {11, 17, 23, 29}</span>",
        }),
        subBar
      );
      const canvas = el("canvas", { class: "viz-canvas" });
      panel.appendChild(canvas);
      body.appendChild(panel);

      const W = 820,
        H = 260;
      const ctx = setupCanvas(canvas, W, H);
      ctx.fillStyle = C.paper;
      ctx.fillRect(0, 0, W, H);
      const pad = { l: 46, r: 16, t: 16, b: 40 };
      const pw = W - pad.l - pad.r,
        ph = H - pad.t - pad.b;
      const yOf = (v) => pad.t + ph * (1 - v);

      ctx.strokeStyle = "#EAE5DA";
      ctx.font = "10px 'JetBrains Mono', monospace";
      ctx.fillStyle = C.muted;
      ctx.textAlign = "right";
      [0, 0.25, 0.5, 0.75, 1.0].forEach((v) => {
        const y = yOf(v);
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(W - pad.r, y);
        ctx.stroke();
        ctx.fillText(`${Math.round(v * 100)}%`, pad.l - 6, y + 3.5);
      });

      const addArr = accMetric === "exact" ? addM.acc_by_modulus : addM.within1_by_modulus;
      const mulArr = accMetric === "exact" ? mulM.acc_by_modulus : mulM.within1_by_modulus;
      const step = pw / addM.moduli.length;

      addM.moduli.forEach((m, i) => {
        const x = pad.l + i * step;
        const hold = addM.is_holdout[i];
        const yA = yOf(addArr[i]);
        ctx.fillStyle = hold ? C.amber : C.teal;
        ctx.globalAlpha = hold ? 0.95 : 0.72;
        ctx.fillRect(x + 2, yA, step - 4, yOf(0) - yA);
        ctx.globalAlpha = 1.0;

        // Overlay var_mul as dark marker dot
        const yM = yOf(mulArr[i]);
        ctx.fillStyle = C.ink;
        ctx.beginPath();
        ctx.arc(x + step / 2, yM, hold ? 3.8 : 2.6, 0, Math.PI * 2);
        ctx.fill();

        if (hold || m % 5 === 0) {
          ctx.fillStyle = hold ? C.amber : C.muted;
          ctx.font = hold ? "600 10px 'JetBrains Mono', monospace" : "9.5px 'JetBrains Mono', monospace";
          ctx.textAlign = "center";
          ctx.fillText(String(m), x + step / 2, H - 20);
        }
      });

      ctx.fillStyle = C.muted;
      ctx.font = "10.5px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillText(
        "Bars = var_add L=1 (amber = unseen primes 11, 17, 23, 29) · Dark dots = var_mul L=2 (~23% unseen)",
        pad.l + pw / 2,
        H - 5
      );
    }

    function renderSpec() {
      const leftPanel = el("div", { class: "viz-panel" });
      leftPanel.appendChild(
        el("div", {
          class: "viz-panel-title",
          html: "<span>Continuous Period Spectrum (T = 2..72)</span><span>var_add vs. var_mul</span>",
        })
      );
      const sCanvas = el("canvas", { class: "viz-canvas" });
      leftPanel.appendChild(sCanvas);

      const rightPanel = el("div", { class: "viz-panel" });
      rightPanel.appendChild(
        el("div", {
          class: "viz-panel-title",
          html: "<span>Per-Token Off-Helix Norm (x = 0..35)</span><span>0 & 1 spikes in var_mul</span>",
        })
      );
      const oCanvas = el("canvas", { class: "viz-canvas" });
      rightPanel.appendChild(oCanvas);
      body.appendChild(el("div", { class: "viz-split-even" }, [leftPanel, rightPanel]));

      // Left: continuous period spectrum
      const W = 420,
        H = 235;
      const ctx = setupCanvas(sCanvas, W, H);
      ctx.fillStyle = C.paper;
      ctx.fillRect(0, 0, W, H);
      const pad = { l: 42, r: 14, t: 16, b: 36 };
      const pw = W - pad.l - pad.r,
        ph = H - pad.t - pad.b;
      const xP = (T) => pad.l + ((T - 2) / 70) * pw;
      const yR = (r) => pad.t + ph * (1 - r);

      ctx.strokeStyle = "#EAE5DA";
      ctx.font = "10px 'JetBrains Mono', monospace";
      ctx.fillStyle = C.muted;
      ctx.textAlign = "right";
      [0, 0.25, 0.5, 0.75, 1.0].forEach((v) => {
        const y = yR(v);
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(W - pad.r, y);
        ctx.stroke();
        ctx.fillText(v.toFixed(2), pad.l - 6, y + 3.5);
      });

      [
        [addM, C.teal],
        [mulM, C.amber],
      ].forEach(([m, col]) => {
        ctx.strokeStyle = col;
        ctx.lineWidth = 2;
        ctx.beginPath();
        m.periods.forEach((T, i) => {
          const x = xP(T),
            y = yR(m.period_r2[i]);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
      });
      ctx.lineWidth = 1;
      ctx.fillStyle = C.muted;
      ctx.textAlign = "center";
      [2, 20, 40, 60, 72].forEach((T) => ctx.fillText(String(T), xP(T), H - 18));
      ctx.fillText("Real period T (teal = var_add T*≈41 · amber = var_mul T*=2)", pad.l + pw / 2, H - 4);

      // Right: per-token off-helix residual norm
      const octx = setupCanvas(oCanvas, W, H);
      octx.fillStyle = C.paper;
      octx.fillRect(0, 0, W, H);
      const maxO = Math.max(...mulM.off_plane_norm, ...addM.off_plane_norm) * 1.1;
      const yO = (v) => pad.t + ph * (1 - v / maxO);
      const step = pw / mulM.off_plane_norm.length;

      octx.strokeStyle = "#EAE5DA";
      octx.font = "10px 'JetBrains Mono', monospace";
      octx.fillStyle = C.muted;
      octx.textAlign = "right";
      [0, maxO * 0.5, maxO].forEach((v) => {
        const y = yO(v);
        octx.beginPath();
        octx.moveTo(pad.l, y);
        octx.lineTo(W - pad.r, y);
        octx.stroke();
        octx.fillText(v.toFixed(1), pad.l - 6, y + 3.5);
      });

      mulM.off_plane_norm.forEach((v, i) => {
        const x = pad.l + i * step;
        octx.fillStyle = i === 0 || i === 1 ? C.crimson : C.amber;
        octx.globalAlpha = i === 0 || i === 1 ? 0.95 : 0.65;
        octx.fillRect(x + 1, yO(v), Math.max(step - 2, 2), yO(0) - yO(v));
      });
      octx.globalAlpha = 1.0;

      // Overlay var_add off-plane norm as teal line
      octx.strokeStyle = C.teal;
      octx.lineWidth = 1.8;
      octx.beginPath();
      addM.off_plane_norm.forEach((v, i) => {
        const x = pad.l + (i + 0.5) * step;
        if (i === 0) octx.moveTo(x, yO(v));
        else octx.lineTo(x, yO(v));
      });
      octx.stroke();
      octx.fillStyle = C.crimson;
      octx.textAlign = "left";
      octx.fillText("x=0,1 spikes", pad.l + 18, pad.t + 12);
      octx.fillStyle = C.muted;
      octx.textAlign = "center";
      octx.fillText("Integer token x = 0..35 (teal line = smooth var_add)", pad.l + pw / 2, H - 4);
    }

    renderTab();
  }

  // =========================================================================
  // 4A. EXP 011 ENCODER COMPARISON: ANGULAR VS TOKEN (Note 04)
  // =========================================================================

  function renderLweEncoders(stage, data) {
    const groups = [
      { key: "angular_0.5", label: "angular · wd=0.5", enc: "angular", wd: 0.5 },
      { key: "angular_1.0", label: "angular · wd=1.0", enc: "angular", wd: 1.0 },
      { key: "token_0.5", label: "token · wd=0.5", enc: "token", wd: 0.5 },
      { key: "token_1.0", label: "token · wd=1.0", enc: "token", wd: 1.0 },
    ];
    const mean = (arr) => arr.reduce((a, b) => a + b, 0) / Math.max(arr.length, 1);
    const agg = groups.map((g) => {
      const rows = data.exp011.filter(
        (r) => r.embed_type === g.enc && Math.abs(r.weight_decay - g.wd) < 1e-6
      );
      return {
        ...g,
        train: mean(rows.map((r) => r.train_acc)),
        noisy: mean(rows.map((r) => r.test_acc)),
        clean: mean(rows.map((r) => r.test_noiseless_acc)),
        rank: mean(rows.map((r) => r.effective_rank)),
        recovered: rows.filter((r) => r.secret_recovered).length,
        total: rows.length,
      };
    });

    const panel = el("div", { class: "viz-panel" });
    panel.appendChild(
      el("div", {
        class: "viz-panel-title",
        html: "<span>Exp 011: Train, Noisy Test, and Denoised Accuracy (3 seeds per group)</span><span>Bayes noisy ceiling at σ=0.5: 68.3%</span>",
      })
    );
    const canvas = el("canvas", { class: "viz-canvas" });
    const legend = el("div", { class: "viz-legend" }, [
      el("span", { class: "viz-legend-item" }, [
        el("span", { class: "viz-swatch", style: `background:${C.stone}` }),
        "Train Acc (noisy labels)",
      ]),
      el("span", { class: "viz-legend-item" }, [
        el("span", { class: "viz-swatch", style: `background:${C.amber}` }),
        "Noisy Test Acc",
      ]),
      el("span", { class: "viz-legend-item" }, [
        el("span", { class: "viz-swatch", style: `background:${C.teal}` }),
        "Denoised Test Acc (clean ⟨a,s⟩)",
      ]),
    ]);
    panel.append(canvas, legend);
    stage.innerHTML = "";
    stage.appendChild(panel);

    const W = 820,
      H = 250;
    const ctx = setupCanvas(canvas, W, H);
    ctx.fillStyle = C.paper;
    ctx.fillRect(0, 0, W, H);
    const pad = { l: 48, r: 24, t: 24, b: 44 };
    const pw = W - pad.l - pad.r,
      ph = H - pad.t - pad.b;
    const yOf = (v) => pad.t + ph * (1 - v);

    ctx.strokeStyle = "#EAE5DA";
    ctx.font = "10.5px 'JetBrains Mono', monospace";
    ctx.fillStyle = C.muted;
    ctx.textAlign = "right";
    [0, 0.25, 0.5, 0.75, 1.0].forEach((v) => {
      const y = yOf(v);
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(W - pad.r, y);
      ctx.stroke();
      ctx.fillText(`${Math.round(v * 100)}%`, pad.l - 6, y + 3.5);
    });

    // Bayes optimal line at sigma=0.5
    const yBayes = yOf(data.bayes_opt["0.5"]);
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = C.crimson;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(pad.l, yBayes);
    ctx.lineTo(W - pad.r, yBayes);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = C.crimson;
    ctx.textAlign = "right";
    ctx.fillText("Bayes optimal noisy acc (68.3%)", W - pad.r - 4, yBayes - 5);

    const step = pw / agg.length;
    agg.forEach((g, i) => {
      const gx = pad.l + i * step;
      const bw = step * 0.22;
      [
        [g.train, C.stone, 0.14],
        [g.noisy, C.amber, 0.39],
        [g.clean, C.teal, 0.64],
      ].forEach(([val, col, off]) => {
        const y = yOf(val);
        ctx.fillStyle = col;
        ctx.fillRect(gx + step * off, y, bw, yOf(0) - y);
        ctx.fillStyle = C.ink;
        ctx.font = "9.5px 'JetBrains Mono', monospace";
        ctx.textAlign = "center";
        ctx.fillText(`${(val * 100).toFixed(0)}%`, gx + step * off + bw / 2, y - 4);
      });

      ctx.fillStyle = g.enc === "angular" ? C.teal : C.crimson;
      ctx.font = "600 10.5px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillText(g.label, gx + step / 2, H - 22);
      ctx.fillStyle = C.muted;
      ctx.font = "9.5px 'JetBrains Mono', monospace";
      ctx.fillText(
        `recovered ${g.recovered}/${g.total} · rank ${g.rank.toFixed(1)}`,
        gx + step / 2,
        H - 8
      );
    });
  }

  // =========================================================================
  // 4B. INTERACTIVE 40-RUN LWE PHASE DIAGRAM + CELL INSPECTOR (Note 04)
  // =========================================================================

  function renderLwePhase(stage, data) {
    let mode = "soft"; // "soft" | "hard" | "attn" | "clean"
    let selH = 3,
      selSigma = 1.5,
      selSeed = 1;

    const hs = data.hs;
    const sigmas = data.sigmas;

    const controls = el("div", { class: "viz-controls" });
    const tabs = el("div", { class: "viz-tabs" });
    const tabBtns = {};
    [
      ["soft", "Soft Circular Phasor (30/30)"],
      ["hard", "Hard Argmax SALSA (18/30)"],
      ["attn", "Peak Head Attention Focus"],
      ["clean", "Denoised Acc (Within ±2)"],
    ].forEach(([id, label]) => {
      const b = el("button", {
        class: `viz-tab ${id === mode ? "is-active" : ""}`,
        text: label,
        onClick: () => {
          mode = id;
          Object.entries(tabBtns).forEach(([k, btn]) =>
            btn.classList.toggle("is-active", k === mode)
          );
          drawAll();
        },
      });
      tabBtns[id] = b;
      tabs.appendChild(b);
    });
    controls.appendChild(tabs);

    const leftPanel = el("div", { class: "viz-panel" });
    const leftTitle = el("div", { class: "viz-panel-title" });
    const gridCanvas = el("canvas", { class: "viz-canvas", style: "cursor:pointer;" });
    leftPanel.append(leftTitle, gridCanvas);

    const rightPanel = el("div", { class: "viz-panel" });
    const rightHeader = el("div", { class: "viz-panel-title" });
    const seedPills = el("div", { class: "viz-pills", style: "margin-bottom:8px;" });
    const s1Btn = el("button", {
      class: "viz-pill is-active",
      text: "Seed 1",
      onClick: () => {
        selSeed = 1;
        s1Btn.classList.add("is-active");
        s2Btn.classList.remove("is-active");
        drawInspector();
      },
    });
    const s2Btn = el("button", {
      class: "viz-pill",
      text: "Seed 2",
      onClick: () => {
        selSeed = 2;
        s2Btn.classList.add("is-active");
        s1Btn.classList.remove("is-active");
        drawInspector();
      },
    });
    seedPills.append(s1Btn, s2Btn);
    const inspCanvas = el("canvas", { class: "viz-canvas" });
    const inspStats = el("div", { class: "viz-metrics-strip" });
    rightPanel.append(rightHeader, seedPills, inspCanvas, inspStats);

    const split = el("div", { class: "viz-split" }, [leftPanel, rightPanel]);
    stage.innerHTML = "";
    stage.append(controls, split);

    const cellRects = [];

    function cellRuns(h, sigma) {
      return data.exp012.filter((r) => r.h === h && Math.abs(r.sigma - sigma) < 1e-6);
    }

    function interpColor(t, palette) {
      const clamped = Math.max(0, Math.min(1, t));
      if (palette === "violet") {
        // Paper -> soft violet -> deep teal/violet
        const r = Math.round(246 - clamped * (246 - 15));
        const g = Math.round(243 - clamped * (243 - 118));
        const b = Math.round(234 - clamped * (234 - 110));
        return `rgb(${r},${g},${b})`;
      }
      if (palette === "rescued") {
        return `rgb(109, 40, 217)`;
      }
      const r = Math.round(246 - clamped * (246 - 15));
      const g = Math.round(243 - clamped * (243 - 118));
      const b = Math.round(234 - clamped * (234 - 110));
      return `rgb(${r},${g},${b})`;
    }

    function drawGrid() {
      const W = 500,
        H = 300;
      const ctx = setupCanvas(gridCanvas, W, H);
      ctx.fillStyle = C.paper;
      ctx.fillRect(0, 0, W, H);

      const pad = { l: 58, r: 16, t: 22, b: 48 };
      const pw = W - pad.l - pad.r,
        ph = H - pad.t - pad.b;
      const cw = pw / sigmas.length,
        ch = ph / hs.length;

      cellRects.length = 0;
      hs.forEach((h, ri) => {
        sigmas.forEach((s, ci) => {
          const runs = cellRuns(h, s);
          const x = pad.l + ci * cw,
            y = pad.t + ri * ch;
          let val = 0,
            text = "",
            fill = "#EFECE4",
            darkText = true;

          if (mode === "soft") {
            const cnt = runs.filter((r) => r.soft_secret_recovered).length;
            const hardCnt = runs.filter((r) => r.secret_recovered).length;
            val = cnt / runs.length;
            text = `${cnt}/${runs.length}`;
            if (cnt > hardCnt) {
              fill = cnt === 2 ? C.violet : "#A78BFA";
              darkText = cnt < 2;
            } else {
              fill = interpColor(val, "teal");
              darkText = val < 0.65;
            }
          } else if (mode === "hard") {
            const cnt = runs.filter((r) => r.secret_recovered).length;
            val = cnt / runs.length;
            text = `${cnt}/${runs.length}`;
            fill = interpColor(val, "teal");
            darkText = val < 0.65;
          } else if (mode === "attn") {
            val =
              runs.reduce((a, r) => a + (r.max_head_secret_mass || 0), 0) /
              Math.max(runs.length, 1);
            text = `${(val * 100).toFixed(0)}%`;
            const norm = Math.max(0, (val - 0.68) / 0.32);
            fill = interpColor(norm, "teal");
            darkText = norm < 0.6;
          } else {
            val =
              runs.reduce((a, r) => a + r.test_within_2, 0) / Math.max(runs.length, 1);
            text = `${(val * 100).toFixed(0)}%`;
            fill = interpColor(val, "teal");
            darkText = val < 0.6;
          }

          ctx.fillStyle = fill;
          ctx.fillRect(x + 2, y + 2, cw - 4, ch - 4);

          if (h === selH && Math.abs(s - selSigma) < 1e-6) {
            ctx.strokeStyle = C.ink;
            ctx.lineWidth = 2.6;
            ctx.strokeRect(x + 2, y + 2, cw - 4, ch - 4);
            ctx.lineWidth = 1;
          }

          ctx.fillStyle = darkText ? C.ink : "#FFFFFF";
          ctx.font = "600 13px 'JetBrains Mono', monospace";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(text, x + cw / 2, y + ch / 2);
          ctx.textBaseline = "alphabetic";
          cellRects.push({ h, sigma: s, x0: x, x1: x + cw, y0: y, y1: y + ch });
        });
      });

      // Dashed crimson reference line for the old fake hard-argmax wall (between sigma=1 and 1.5)
      const wallX = pad.l + 3 * cw;
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = C.crimson;
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.moveTo(wallX, pad.t - 4);
      ctx.lineTo(wallX, pad.t + ph + 4);
      ctx.stroke();
      ctx.restore();

      // Axis labels
      ctx.fillStyle = C.muted;
      ctx.font = "11px 'JetBrains Mono', monospace";
      ctx.textAlign = "right";
      hs.forEach((h, ri) => {
        ctx.fillStyle = h === 5 ? C.crimson : C.muted;
        ctx.fillText(`h = ${h}`, pad.l - 8, pad.t + ri * ch + ch / 2 + 4);
      });
      ctx.textAlign = "center";
      sigmas.forEach((s, ci) => {
        ctx.fillStyle = C.muted;
        ctx.fillText(`σ=${s}`, pad.l + ci * cw + cw / 2, pad.t + ph + 18);
      });
      ctx.fillStyle = C.muted;
      ctx.font = "10px 'JetBrains Mono', monospace";
      ctx.fillText(
        mode === "soft"
          ? "Violet = rescued past old argmax wall (dashed crimson) · Click any cell"
          : "Dashed crimson = hard-argmax collapse line (σ=1.5) · Click any cell",
        pad.l + pw / 2,
        H - 8
      );

      const titles = {
        soft: "Soft Circular-Phasor Recovery (31/40 total · 30/30 for h≤4)",
        hard: "Hard-Argmax SALSA Recovery (18/40 · collapses at σ=1.5)",
        attn: "Peak Single-Head Attention Mass onto Active Secret Coords",
        clean: "Denoised Predictions Within ±2 of True ⟨a, s⟩ mod 29",
      };
      leftTitle.innerHTML = `<span>${titles[mode]}</span><span>q=29, n=7</span>`;
    }

    function fmtSecret(arr) {
      return (
        "(" +
        arr
          .map((v) => (v === 28 ? "−1" : v === 1 ? "+1" : String(v)))
          .join(", ") +
        ")"
      );
    }

    function drawInspector() {
      const run =
        data.exp012.find(
          (r) =>
            r.h === selH && Math.abs(r.sigma - selSigma) < 1e-6 && r.seed === selSeed
        ) || data.exp012[0];

      rightHeader.innerHTML = `<span>Cell Inspector: h=${run.h}, σ=${run.sigma}</span><span>${
        run.soft_secret_recovered ? "Soft ✓" : "Soft ✗"
      } · ${run.secret_recovered ? "Hard ✓" : "Hard ✗"}</span>`;

      const W = 340,
        H = 235;
      const ctx = setupCanvas(inspCanvas, W, H);
      ctx.fillStyle = C.paper;
      ctx.fillRect(0, 0, W, H);

      // Top half: 7 x 29 differential vote heatmap
      const padL = 34,
        padR = 10,
        hmTop = 20,
        hmH = 106;
      const cw = (W - padL - padR) / 29;
      const rh = hmH / 7;

      ctx.fillStyle = C.muted;
      ctx.font = "9.5px 'JetBrains Mono', monospace";
      ctx.textAlign = "left";
      ctx.fillText("Differential vote distribution Δ mod 29 (circle = true s_j)", padL, 12);

      for (let j = 0; j < 7; j++) {
        const row = run.diff_hist[j];
        const maxR = Math.max(...row, 0.05);
        for (let qv = 0; qv < 29; qv++) {
          const t = row[qv] / maxR;
          const r = Math.round(248 - t * (248 - 180));
          const g = Math.round(245 - t * (245 - 83));
          const b = Math.round(238 - t * (238 - 9));
          ctx.fillStyle = `rgb(${r},${g},${b})`;
          ctx.fillRect(padL + qv * cw, hmTop + j * rh, cw - 0.5, rh - 1);
        }
        // Highlight true secret entry with crisp teal ring
        const ts = run.true_secret[j];
        ctx.strokeStyle = C.teal;
        ctx.lineWidth = 1.6;
        ctx.strokeRect(padL + ts * cw + 0.5, hmTop + j * rh + 0.5, cw - 1.5, rh - 2);
        ctx.lineWidth = 1;

        ctx.fillStyle = ts !== 0 ? C.teal : C.faint;
        ctx.textAlign = "right";
        ctx.fillText(`j=${j}`, padL - 5, hmTop + j * rh + rh * 0.72);
      }

      // Bottom half: 7-coordinate attention focus profile
      const atTop = 152,
        atH = 62;
      ctx.fillStyle = C.muted;
      ctx.textAlign = "left";
      ctx.fillText(
        `Mean attention profile (peak head on secret: ${pct(run.max_head_secret_mass)})`,
        padL,
        143
      );
      const prof = run.attn_coord_profile;
      const maxP = Math.max(...prof, 0.25) * 1.15;
      const bw = (W - padL - padR) / 7;
      prof.forEach((v, j) => {
        const isNz = run.true_secret[j] !== 0;
        const bh = (v / maxP) * atH;
        ctx.fillStyle = isNz ? C.teal : C.stone;
        ctx.fillRect(padL + j * bw + 6, atTop + atH - bh, bw - 12, bh);
        ctx.fillStyle = isNz ? C.teal : C.muted;
        ctx.textAlign = "center";
        ctx.fillText(`a_${j}`, padL + j * bw + bw / 2, atTop + atH + 13);
      });

      inspStats.innerHTML = "";
      [
        ["True s", fmtSecret(run.true_secret)],
        ["Soft Phasor", fmtSecret(run.soft_recovered_secret)],
        ["Hard Argmax", fmtSecret(run.recovered_secret)],
        ["Within ±2", pct(run.test_within_2)],
      ].forEach(([lbl, val]) => {
        inspStats.appendChild(
          el("div", { class: "viz-stat" }, [
            el("div", { class: "viz-stat-label", text: lbl }),
            el("div", {
              class: "viz-stat-val",
              style: "font-size:11.5px;",
              text: val,
            }),
          ])
        );
      });
    }

    function drawAll() {
      drawGrid();
      drawInspector();
    }

    gridCanvas.addEventListener("click", (e) => {
      const rect = gridCanvas.getBoundingClientRect();
      const mx = ((e.clientX - rect.left) / rect.width) * 500;
      const my = ((e.clientY - rect.top) / rect.height) * 300;
      const hit = cellRects.find(
        (c) => mx >= c.x0 && mx <= c.x1 && my >= c.y0 && my <= c.y1
      );
      if (hit) {
        selH = hit.h;
        selSigma = hit.sigma;
        drawAll();
      }
    });

    drawAll();
  }

  // =========================================================================
  // 5. PLATONIC CLOCKS, MIGRATING CIRCUITS (Lab 5 — Exp 013)
  // =========================================================================

  function renderActivationMigration(stage, data) {
    let metric = "attn_2d"; // "attn_2d" | "const_attn_acc" | "K_share"
    let selName = "act_tanh_s2";

    const acts = data.activations;
    const actLabels = { sq: "x² (sq)", relu: "ReLU", gelu: "GELU", tanh: "tanh (odd)" };
    const actColors = { sq: C.teal, relu: C.teal, gelu: C.amber, tanh: C.crimson };

    const controls = el("div", { class: "viz-controls" });
    const tabs = el("div", { class: "viz-tabs" });
    const tabBtns = {};
    [
      ["attn_2d", "Attn 2-D Bilinear Share"],
      ["const_attn_acc", "Causal Attn Freeze Acc"],
      ["K_share", "Platonic W_E Sparsity"],
    ].forEach(([id, label]) => {
      const b = el("button", {
        class: `viz-tab ${id === metric ? "is-active" : ""}`,
        text: label,
        onClick: () => {
          metric = id;
          Object.entries(tabBtns).forEach(([k, btn]) =>
            btn.classList.toggle("is-active", k === metric)
          );
          drawAll();
        },
      });
      tabBtns[id] = b;
      tabs.appendChild(b);
    });
    controls.appendChild(tabs);

    const leftPanel = el("div", { class: "viz-panel" });
    const leftTitle = el("div", { class: "viz-panel-title" });
    const stripCanvas = el("canvas", { class: "viz-canvas", style: "cursor:pointer;" });
    leftPanel.append(leftTitle, stripCanvas);

    const rightPanel = el("div", { class: "viz-panel" });
    const rightTitle = el("div", { class: "viz-panel-title" });
    const inspCanvas = el("canvas", { class: "viz-canvas" });
    const inspStats = el("div", { class: "viz-metrics-strip" });
    rightPanel.append(rightTitle, inspCanvas, inspStats);

    stage.innerHTML = "";
    stage.append(controls, el("div", { class: "viz-split" }, [leftPanel, rightPanel]));

    const hitPts = [];

    function drawStrip() {
      const W = 520,
        H = 270;
      const ctx = setupCanvas(stripCanvas, W, H);
      ctx.fillStyle = C.paper;
      ctx.fillRect(0, 0, W, H);

      const pad = { l: 50, r: 18, t: 20, b: 44 };
      const pw = W - pad.l - pad.r,
        ph = H - pad.t - pad.b;
      const yOf = (v) => pad.t + ph * (1 - v);

      ctx.strokeStyle = "#EAE5DA";
      ctx.font = "10.5px 'JetBrains Mono', monospace";
      ctx.fillStyle = C.muted;
      ctx.textAlign = "right";
      [0, 0.25, 0.5, 0.75, 1.0].forEach((v) => {
        const y = yOf(v);
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(W - pad.r, y);
        ctx.stroke();
        ctx.fillText(`${Math.round(v * 100)}%`, pad.l - 6, y + 3.5);
      });

      hitPts.length = 0;
      const step = pw / acts.length;
      acts.forEach((act, ai) => {
        const cx = pad.l + (ai + 0.5) * step;
        const rows = data.runs.filter((r) => r.act_fn === act);
        const conv = rows.filter((r) => r.test_acc >= 0.9);
        const meanV =
          conv.reduce((a, r) => a + r[metric], 0) / Math.max(conv.length, 1);

        // Soft bar showing converged mean
        const bw = step * 0.44;
        const ym = yOf(meanV);
        ctx.fillStyle = actColors[act];
        ctx.globalAlpha = 0.2;
        ctx.fillRect(cx - bw / 2, ym, bw, yOf(0) - ym);
        ctx.globalAlpha = 1.0;
        ctx.strokeStyle = actColors[act];
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.moveTo(cx - bw / 2, ym);
        ctx.lineTo(cx + bw / 2, ym);
        ctx.stroke();
        ctx.lineWidth = 1;

        rows.forEach((r, ri) => {
          const jx = cx + (ri - 1.5) * 14;
          const jy = yOf(r[metric]);
          const isSel = r.name === selName;
          const isConv = r.test_acc >= 0.9;
          ctx.fillStyle = isConv ? actColors[act] : C.stone;
          ctx.beginPath();
          ctx.arc(jx, jy, isSel ? 7.2 : 5.4, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = isSel ? C.ink : "#FFFFFF";
          ctx.lineWidth = isSel ? 2.2 : 1.2;
          ctx.stroke();
          ctx.lineWidth = 1;
          hitPts.push({ name: r.name, x: jx, y: jy });
        });

        ctx.fillStyle = act === "tanh" ? C.crimson : C.ink;
        ctx.font = "600 11px 'JetBrains Mono', monospace";
        ctx.textAlign = "center";
        ctx.fillText(actLabels[act], cx, H - 22);
      });

      const captions = {
        attn_2d: "Bilinear 2-D Fourier share in Attention output (click any seed dot)",
        const_attn_acc: "Test accuracy after freezing Attention weights at '=' to their mean",
        K_share: "Fraction of W_E energy inside sparse discrete-log support K (Platonic!)",
      };
      ctx.fillStyle = C.muted;
      ctx.font = "10px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillText(captions[metric], pad.l + pw / 2, H - 6);

      const titles = {
        attn_2d: "Where Multiplication Happens (MLP → Attention)",
        const_attn_acc: "Causal Attention-Freeze Ablation",
        K_share: "Embedding Representation Sparsity (W_E)",
      };
      leftTitle.innerHTML = `<span>${titles[metric]}</span><span>15/16 converged · hollow gray = unconverged</span>`;
    }

    function drawInspector() {
      const r = data.runs.find((x) => x.name === selName) || data.runs[0];
      rightTitle.innerHTML = `<span>${r.name} (${actLabels[r.act_fn]})</span><span>test ${pct(
        r.test_acc
      )}</span>`;

      const W = 330,
        H = 210;
      const ctx = setupCanvas(inspCanvas, W, H);
      ctx.fillStyle = C.paper;
      ctx.fillRect(0, 0, W, H);

      // Stacked horizontal bars for attn_out, mlp_pre, mlp_out: 1-D linear vs 2-D bilinear vs other
      const stages = [
        { label: "Attn out", v1d: r.attn_1d, v2d: r.attn_2d },
        { label: "MLP pre", v1d: r.pre_1d, v2d: r.pre_2d },
        { label: "MLP out", v1d: r.mlp_1d, v2d: r.mlp_2d },
      ];
      const padL = 68,
        padR = 14,
        bw = W - padL - padR;

      ctx.fillStyle = C.muted;
      ctx.font = "9.5px 'JetBrains Mono', monospace";
      ctx.textAlign = "left";
      ctx.fillText("2-D Fourier split: 1-D linear (teal) vs 2-D product (crimson)", 10, 16);

      stages.forEach((st, idx) => {
        const y = 34 + idx * 46;
        const h = 22;
        const w1 = st.v1d * bw;
        const w2 = st.v2d * bw;
        const wOther = Math.max(0, bw - w1 - w2);

        ctx.fillStyle = C.ink;
        ctx.font = "10.5px 'JetBrains Mono', monospace";
        ctx.textAlign = "right";
        ctx.fillText(st.label, padL - 8, y + 14);

        ctx.fillStyle = C.teal;
        ctx.fillRect(padL, y, w1, h);
        ctx.fillStyle = C.crimson;
        ctx.fillRect(padL + w1, y, w2, h);
        ctx.fillStyle = "#E4DFD4";
        ctx.fillRect(padL + w1 + w2, y, wOther, h);

        ctx.font = "600 9.5px 'JetBrains Mono', monospace";
        ctx.textAlign = "center";
        if (w1 > 34) {
          ctx.fillStyle = "#FFFFFF";
          ctx.fillText(`${Math.round(st.v1d * 100)}%`, padL + w1 / 2, y + 14);
        }
        if (w2 > 34) {
          ctx.fillStyle = "#FFFFFF";
          ctx.fillText(`${Math.round(st.v2d * 100)}%`, padL + w1 + w2 / 2, y + 14);
        }
      });

      // Bottom summary note inside canvas
      ctx.fillStyle = C.muted;
      ctx.font = "10px 'JetBrains Mono', monospace";
      ctx.textAlign = "left";
      ctx.fillText(
        `Primaries P = (${r.primaries.join(", ")})`,
        10,
        H - 22
      );
      ctx.fillText(
        r.helpers.length
          ? `Helpers H = (${r.helpers.join(", ")}) · mult = (${r.helper_mult.join(", ")})`
          : "Helpers H = none above 5% threshold",
        10,
        H - 7
      );

      inspStats.innerHTML = "";
      [
        ["Attn 2-D", pct(r.attn_2d)],
        ["Freeze Attn", pct(r.const_attn_acc)],
        ["Attn R² (cos/sin)", r.r2_attn_prim.toFixed(2)],
        ["MLP |corr|", r.mlp_linearity.toFixed(2)],
      ].forEach(([lbl, val]) => {
        inspStats.appendChild(
          el("div", { class: "viz-stat" }, [
            el("div", { class: "viz-stat-label", text: lbl }),
            el("div", { class: "viz-stat-val", text: val }),
          ])
        );
      });
    }

    function drawAll() {
      drawStrip();
      drawInspector();
    }

    stripCanvas.addEventListener("click", (e) => {
      const rect = stripCanvas.getBoundingClientRect();
      const mx = ((e.clientX - rect.left) / rect.width) * 520;
      const my = ((e.clientY - rect.top) / rect.height) * 270;
      let best = null,
        bestD = 20;
      hitPts.forEach((p) => {
        const d = Math.hypot(p.x - mx, p.y - my);
        if (d < bestD) {
          bestD = d;
          best = p.name;
        }
      });
      if (best) {
        selName = best;
        drawAll();
      }
    });

    drawAll();
  }

  // =========================================================================
  // 5B. CIRCUIT AUTOPSY: 2-D FOURIER (ka, kb) HEATMAPS OF ATTN_OUT VS MLP_OUT
  // =========================================================================

  function renderCircuitAutopsy(stage, data) {
    const featured = [
      { name: "act_sq_s2", label: "x² (MLP)", cls: "" },
      { name: "act_relu_s1", label: "ReLU (MLP)", cls: "" },
      { name: "act_gelu_s2", label: "GELU (Hybrid)", cls: "is-amber" },
      { name: "act_tanh_s2", label: "tanh (Attn)", cls: "is-violet" },
    ];
    let selName = "act_tanh_s2";
    let hoverCell = null;

    const controls = el("div", { class: "viz-controls" });
    const pills = el("div", { class: "viz-pills" });
    const pillEls = {};
    featured.forEach((f) => {
      const btn = el("button", {
        class: `viz-pill ${f.cls} ${f.name === selName ? "is-active" : ""}`,
        text: f.label,
        onClick: () => {
          selName = f.name;
          hoverCell = null;
          Object.entries(pillEls).forEach(([k, b]) =>
            b.classList.toggle("is-active", k === selName)
          );
          selDrop.value = selName;
          draw();
        },
      });
      pillEls[f.name] = btn;
      pills.appendChild(btn);
    });

    const selDrop = el("select", {
      style:
        "font-family:var(--font-mono);font-size:11.5px;padding:4px 8px;border:1px solid var(--border);border-radius:5px;background:var(--paper);color:var(--ink);",
      onChange: (e) => {
        selName = e.target.value;
        hoverCell = null;
        Object.entries(pillEls).forEach(([k, b]) =>
          b.classList.toggle("is-active", k === selName)
        );
        draw();
      },
    });
    data.runs.forEach((r) => {
      const opt = el("option", {
        value: r.name,
        text: `${r.name} (attn2D ${Math.round(r.attn_2d * 100)}%)`,
      });
      if (r.name === selName) opt.selected = true;
      selDrop.appendChild(opt);
    });
    controls.append(pills, selDrop);

    const leftPanel = el("div", { class: "viz-panel" });
    const leftTitle = el("div", { class: "viz-panel-title" });
    const attnCanvas = el("canvas", { class: "viz-canvas" });
    leftPanel.append(leftTitle, attnCanvas);

    const rightPanel = el("div", { class: "viz-panel" });
    const rightTitle = el("div", { class: "viz-panel-title" });
    const mlpCanvas = el("canvas", { class: "viz-canvas" });
    rightPanel.append(rightTitle, mlpCanvas);

    const readout = el("div", { class: "viz-metrics-strip" });
    stage.innerHTML = "";
    stage.append(controls, el("div", { class: "viz-split-even" }, [leftPanel, rightPanel]), readout);

    function drawMatrix(canvas, mat, freqs, palette) {
      const W = 400,
        H = 310;
      const ctx = setupCanvas(canvas, W, H);
      ctx.fillStyle = C.paper;
      ctx.fillRect(0, 0, W, H);

      const m = freqs.length;
      const pad = { l: 54, r: 20, t: 36, b: 36 };
      const size = Math.min(W - pad.l - pad.r, H - pad.t - pad.b);
      const ox = pad.l + (W - pad.l - pad.r - size) / 2;
      const oy = pad.t;
      const cell = size / m;

      // Subtle guide highlighting Row 0 / Col 0 (1-D axes) vs Diagonal (2-D products)
      for (let i = 0; i < m; i++) {
        for (let j = 0; j < m; j++) {
          const x = ox + j * cell;
          const y = oy + i * cell;
          const v = mat[i][j];
          const isAxis = (i === 0) !== (j === 0);
          const isDiag = i > 0 && i === j;
          const t = Math.min(1, Math.pow(v / 0.65, 0.72));

          if (i === 0 && j === 0) {
            ctx.fillStyle = "#EDE8DD";
          } else if (isAxis) {
            // Warm teal ramp for 1-D linear sums f(a) or g(b)
            const r = Math.round(248 - t * (248 - 15));
            const g = Math.round(246 - t * (246 - 118));
            const b = Math.round(240 - t * (240 - 110));
            ctx.fillStyle = `rgb(${r},${g},${b})`;
          } else if (isDiag) {
            // Crimson ramp for 2-D bilinear products cos(k(a+b))
            const r = Math.round(248 - t * (248 - 190));
            const g = Math.round(246 - t * (246 - 18));
            const b = Math.round(240 - t * (240 - 60));
            ctx.fillStyle = `rgb(${r},${g},${b})`;
          } else {
            const r = Math.round(248 - t * (248 - 180));
            const g = Math.round(246 - t * (246 - 83));
            const b = Math.round(240 - t * (240 - 9));
            ctx.fillStyle = `rgb(${r},${g},${b})`;
          }
          ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);

          if (isAxis) {
            ctx.strokeStyle = "rgba(15,118,110,0.22)";
            ctx.strokeRect(x + 1, y + 1, cell - 2, cell - 2);
          } else if (isDiag) {
            ctx.strokeStyle = "rgba(190,18,60,0.28)";
            ctx.strokeRect(x + 1, y + 1, cell - 2, cell - 2);
          }

          if (hoverCell && hoverCell.i === i && hoverCell.j === j) {
            ctx.strokeStyle = C.ink;
            ctx.lineWidth = 2;
            ctx.strokeRect(x + 1.5, y + 1.5, cell - 3, cell - 3);
            ctx.lineWidth = 1;
          }

          if (i === 0 && j === 0) {
            ctx.fillStyle = C.faint;
            ctx.font = "9px 'JetBrains Mono', monospace";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText("DC", x + cell / 2, y + cell / 2);
          } else if (v >= 0.01) {
            ctx.fillStyle = t > 0.5 ? "#FFFFFF" : C.ink;
            ctx.font = `${m > 6 ? 9 : 10.5}px 'JetBrains Mono', monospace`;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(`${Math.round(v * 100)}%`, x + cell / 2, y + cell / 2);
          }
        }
      }
      ctx.textBaseline = "alphabetic";

      // Labels along top (k_b) and left (k_a)
      ctx.fillStyle = C.muted;
      ctx.font = "10.5px 'JetBrains Mono', monospace";
      freqs.forEach((f, idx) => {
        const lbl = f === 0 ? "0" : String(f);
        ctx.textAlign = "center";
        ctx.fillText(lbl, ox + (idx + 0.5) * cell, oy - 8);
        ctx.textAlign = "right";
        ctx.fillText(lbl, ox - 8, oy + (idx + 0.5) * cell + 3.5);
      });
      ctx.textAlign = "center";
      ctx.fillStyle = C.muted;
      ctx.font = "10px 'JetBrains Mono', monospace";
      ctx.fillText("Frequency k_b (top) vs k_a (left) on (Z/113)* torus", ox + size / 2, H - 10);
      return { ox, oy, cell, m };
    }

    let boxL = null,
      boxR = null;

    function draw() {
      const r = data.runs.find((x) => x.name === selName) || data.runs[0];
      const freqs = r.autopsy_freqs;
      const sumA = r.attn_fourier_grid.flat().reduce((a, b) => a + b, 0);
      const sumM = r.mlp_fourier_grid.flat().reduce((a, b) => a + b, 0);

      leftTitle.innerHTML = `<span>Attn output (before MLP)</span><span>${pct(sumA)} shown</span>`;
      rightTitle.innerHTML = `<span>MLP output (after MLP)</span><span>${pct(sumM)} shown</span>`;

      boxL = drawMatrix(attnCanvas, r.attn_fourier_grid, freqs, "attn");
      boxR = drawMatrix(mlpCanvas, r.mlp_fourier_grid, freqs, "mlp");

      readout.innerHTML = "";
      let cellLabel = "Hover any (k_a, k_b) cell";
      let cellVal = "Teal L-shape = 1-D · Crimson diag = 2-D";
      if (hoverCell && hoverCell.i < freqs.length && hoverCell.j < freqs.length) {
        const ka = freqs[hoverCell.i],
          kb = freqs[hoverCell.j];
        const va = r.attn_fourier_grid[hoverCell.i][hoverCell.j];
        const vm = r.mlp_fourier_grid[hoverCell.i][hoverCell.j];
        const kind =
          ka === 0 && kb === 0
            ? "DC mean"
            : ka === 0 || kb === 0
            ? "1-D linear term"
            : ka === kb
            ? "2-D diagonal product"
            : "Cross term";
        cellLabel = `Cell (${ka}, ${kb}) · ${kind}`;
        cellVal = `Attn ${pct(va)} → MLP ${pct(vm)}`;
      }
      [
        ["Run", `${r.name} (${r.act_fn})`],
        ["Attn 1-D / 2-D", `${Math.round(r.attn_1d * 100)}% / ${Math.round(r.attn_2d * 100)}%`],
        ["Freeze Attn Acc", pct(r.const_attn_acc)],
        [cellLabel, cellVal],
      ].forEach(([lbl, val]) => {
        readout.appendChild(
          el("div", { class: "viz-stat" }, [
            el("div", { class: "viz-stat-label", text: lbl }),
            el("div", { class: "viz-stat-val", style: "font-size:12px;", text: val }),
          ])
        );
      });
    }

    function bindHover(canvas, getBox) {
      canvas.addEventListener("pointermove", (e) => {
        const box = getBox();
        if (!box) return;
        const rect = canvas.getBoundingClientRect();
        const mx = ((e.clientX - rect.left) / rect.width) * 400;
        const my = ((e.clientY - rect.top) / rect.height) * 310;
        const j = Math.floor((mx - box.ox) / box.cell);
        const i = Math.floor((my - box.oy) / box.cell);
        if (i >= 0 && i < box.m && j >= 0 && j < box.m) {
          if (!hoverCell || hoverCell.i !== i || hoverCell.j !== j) {
            hoverCell = { i, j };
            draw();
          }
        } else if (hoverCell) {
          hoverCell = null;
          draw();
        }
      });
      canvas.addEventListener("pointerleave", () => {
        if (hoverCell) {
          hoverCell = null;
          draw();
        }
      });
    }

    bindHover(attnCanvas, () => boxL);
    bindHover(mlpCanvas, () => boxR);
    draw();
  }

  // =========================================================================
  // 6A. PLAYABLE 3-D VERNIER CORKSCREW CIRCUIT STEPPER (Note 06)
  // =========================================================================

  function renderHelixCircuitPlayer(stage, data) {
    let sweepIdx = 0;
    let modeKey = "intact";
    let stepB = 0;
    let playing = true;
    let yaw = 0.58;
    let pitch = 0.30;
    let dragging = false;
    let lastX = 0;
    let lastY = 0;
    let lastTick = 0;

    const modeMeta = [
      ["intact", "Intact", ""],
      ["kill_wrap_gates", "Kill Wrap Gates", "is-amber"],
      ["kill_nowrap_gates", "Kill No-Wrap Gates", "is-amber"],
      ["kill_spine", "Kill Spine", "is-violet"],
      ["freeze_attn", "Freeze Attn", "is-violet"],
    ];

    const controlsTop = el("div", { class: "viz-controls" });
    const sweepPills = el("div", { class: "viz-pills" });
    const sweepBtns = [];
    data.sweeps.forEach((sw, i) => {
      const btn = el("button", {
        class: `viz-pill ${i === sweepIdx ? "is-active" : ""}`,
        text: `m=${sw.m} (a=${sw.a})`,
        onClick: () => {
          sweepIdx = i;
          stepB = 0;
          sweepBtns.forEach((b, j) => b.classList.toggle("is-active", j === sweepIdx));
          syncSliderRange();
          drawAll();
        },
      });
      sweepBtns.push(btn);
      sweepPills.appendChild(btn);
    });

    const playRow = el("div", { class: "viz-slider-row" });
    const playBtn = el("button", {
      class: "viz-pill is-active",
      text: "Pause",
      onClick: () => {
        playing = !playing;
        playBtn.textContent = playing ? "Pause" : "Play";
        playBtn.classList.toggle("is-active", playing);
      },
    });
    const bLabel = el("span", {
      style: "font-family:var(--font-mono);font-size:11.5px;min-width:44px;",
      text: "b = 0",
    });
    const bSlider = el("input", {
      type: "range",
      min: "0",
      max: String(data.sweeps[0].m - 1),
      value: "0",
      onInput: (e) => {
        playing = false;
        playBtn.textContent = "Play";
        playBtn.classList.remove("is-active");
        stepB = Number(e.target.value);
        drawAll();
      },
    });
    playRow.append(playBtn, bLabel, bSlider);
    controlsTop.append(sweepPills, playRow);

    const controlsMode = el("div", { class: "viz-controls", style: "margin-top:-4px;" });
    const modePills = el("div", { class: "viz-pills" });
    const modeBtns = {};
    modeMeta.forEach(([key, label, cls]) => {
      const btn = el("button", {
        class: `viz-pill ${cls} ${key === modeKey ? "is-active" : ""}`,
        text: label,
        onClick: () => {
          modeKey = key;
          Object.entries(modeBtns).forEach(([k, b]) => b.classList.toggle("is-active", k === modeKey));
          drawAll();
        },
      });
      modeBtns[key] = btn;
      modePills.appendChild(btn);
    });
    controlsMode.appendChild(modePills);

    const leftPanel = el("div", { class: "viz-panel" });
    const leftTitle = el("div", { class: "viz-panel-title" });
    const canvas3d = el("canvas", { class: "viz-canvas is-draggable" });
    leftPanel.append(leftTitle, canvas3d);

    const rightPanel = el("div", { class: "viz-panel" });
    const rightTitle = el("div", { class: "viz-panel-title" });
    const canvasReadout = el("canvas", { class: "viz-canvas", style: "cursor:pointer;" });
    rightPanel.append(rightTitle, canvasReadout);

    const split = el("div", { class: "viz-split-even" }, [leftPanel, rightPanel]);
    const stats = el("div", { class: "viz-metrics-strip" });

    stage.innerHTML = "";
    stage.append(controlsTop, controlsMode, split, stats);

    function curSweep() {
      return data.sweeps[sweepIdx];
    }

    function curMode() {
      return curSweep().modes[modeKey];
    }

    function syncSliderRange() {
      const sw = curSweep();
      bSlider.max = String(sw.m - 1);
      if (stepB >= sw.m) stepB = 0;
      bSlider.value = String(stepB);
    }

    function proj3d(x, y, z, W, H) {
      const cy = Math.cos(yaw),
        sy = Math.sin(yaw);
      const cp = Math.cos(pitch),
        sp = Math.sin(pitch);
      const x1 = x * cy - y * sy;
      const y1 = x * sy + y * cy;
      const y2 = y1 * cp - z * sp;
      const z2 = y1 * sp + z * cp;
      const dist = 3.2;
      const persp = dist / (dist - y2 * 0.55);
      const scale = Math.min(W, H) * 0.37;
      return {
        sx: W * 0.5 + x1 * scale * persp,
        sy: H * 0.52 - z2 * scale * persp,
        depth: y2,
      };
    }

    function draw3D() {
      const sw = curSweep();
      const md = curMode();
      const fr = md.frames[stepB];
      const prevFr = stepB > 0 ? md.frames[stepB - 1] : null;
      const W = 420,
        H = 365;
      const ctx = setupCanvas(canvas3d, W, H);
      ctx.fillStyle = C.paper;
      ctx.fillRect(0, 0, W, H);

      const coords = data.coords_3d;
      const pts = coords.map((pt, idx) => ({ idx, ...proj3d(pt[0], pt[1], pt[2], W, H) }));

      // Central spine axis
      const sp0 = proj3d(0, 0, -0.92, W, H);
      const sp1 = proj3d(0, 0, 0.92, W, H);
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = modeKey === "kill_spine" ? "rgba(190,18,60,0.35)" : "#D8D2C6";
      ctx.lineWidth = modeKey === "kill_spine" ? 1.8 : 1.1;
      ctx.beginPath();
      ctx.moveTo(sp0.sx, sp0.sy);
      ctx.lineTo(sp1.sx, sp1.sy);
      ctx.stroke();
      ctx.restore();

      // Modulus ceiling plane ring at z(m)
      const zm = coords[sw.m][2];
      ctx.save();
      ctx.strokeStyle = "rgba(180,83,9,0.45)";
      ctx.fillStyle = "rgba(254,243,199,0.22)";
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      for (let i = 0; i <= 48; i++) {
        const ang = (2 * Math.PI * i) / 48;
        const p = proj3d(0.76 * Math.cos(ang), 0.76 * Math.sin(ang), zm, W, H);
        if (i === 0) ctx.moveTo(p.sx, p.sy);
        else ctx.lineTo(p.sx, p.sy);
      }
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.restore();

      // Helix backbone curve
      ctx.strokeStyle = "rgba(15,118,110,0.36)";
      ctx.lineWidth = 1.7;
      ctx.beginPath();
      pts.forEach((p, i) => {
        if (i === 0) ctx.moveTo(p.sx, p.sy);
        else ctx.lineTo(p.sx, p.sy);
      });
      ctx.stroke();

      // Attention-weighted arcs connecting a, b, m toward the predicted answer
      const pA = pts[sw.a];
      const pB = pts[fr.b];
      const pM = pts[sw.m];
      const pPred = pts[Math.min(fr.pred, pts.length - 1)];
      const [wa, wb, wm] = fr.aw;
      const blueB = "#2563EB";
      [
        [pA, wa, C.teal],
        [pB, wb, blueB],
        [pM, wm, C.amber],
      ].forEach(([src, w, col]) => {
        ctx.save();
        ctx.strokeStyle = col;
        ctx.globalAlpha = Math.min(0.85, 0.18 + w * 1.4);
        ctx.lineWidth = 1.1 + w * 3.2;
        ctx.beginPath();
        const mx = (src.sx + pPred.sx) * 0.5;
        const my = (src.sy + pPred.sy) * 0.5 - 18;
        ctx.moveTo(src.sx, src.sy);
        ctx.quadraticCurveTo(mx, my, pPred.sx, pPred.sy);
        ctx.stroke();
        ctx.restore();
      });

      // Jump arc from previous prediction to current prediction (dramatic at wrap crossing!)
      if (prevFr && prevFr.pred !== fr.pred) {
        const pPrev = pts[Math.min(prevFr.pred, pts.length - 1)];
        const isWrapJump = Math.abs(fr.pred - prevFr.pred) >= Math.floor(sw.m / 2);
        ctx.save();
        ctx.strokeStyle = isWrapJump ? C.violet : C.teal;
        ctx.lineWidth = isWrapJump ? 2.4 : 1.3;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        const cx = (pPrev.sx + pPred.sx) * 0.5 + (isWrapJump ? 36 : 0);
        const cy = (pPrev.sy + pPred.sy) * 0.5;
        ctx.moveTo(pPrev.sx, pPrev.sy);
        ctx.quadraticCurveTo(cx, cy, pPred.sx, pPred.sy);
        ctx.stroke();
        ctx.restore();
      }

      // Draw all tokens back-to-front
      const sorted = [...pts].sort((a, b) => a.depth - b.depth);
      const isOk = fr.pred === fr.y;
      sorted.forEach((p) => {
        const isA = p.idx === sw.a;
        const isB = p.idx === fr.b;
        const isM = p.idx === sw.m;
        const isPred = p.idx === fr.pred;
        const isTrue = p.idx === fr.y;
        const inMod = p.idx < sw.m;

        // Outer halo for predicted answer: teal=no-wrap ok, violet=wrapped ok, crimson=ERROR!
        if (isPred) {
          ctx.beginPath();
          ctx.arc(p.sx, p.sy, 11.5, 0, Math.PI * 2);
          ctx.fillStyle = !isOk
            ? "rgba(190,18,60,0.22)"
            : fr.q
              ? "rgba(109,40,217,0.20)"
              : "rgba(15,118,110,0.20)";
          ctx.fill();
          ctx.strokeStyle = !isOk ? C.crimson : fr.q ? C.violet : C.teal;
          ctx.lineWidth = 2.2;
          ctx.stroke();
        } else if (isTrue && !isOk) {
          ctx.save();
          ctx.setLineDash([2, 2]);
          ctx.strokeStyle = C.teal;
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.arc(p.sx, p.sy, 9.5, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        }

        let rad = inMod ? 3.2 : 2.2;
        let fill = inMod ? "#A6A095" : "#D6D1C4";
        if (isM) {
          rad = 6.2;
          fill = C.amber;
        }
        if (isA) {
          rad = 6.4;
          fill = C.teal;
        }
        if (isB) {
          rad = 6.8;
          fill = blueB;
        }

        ctx.fillStyle = fill;
        ctx.beginPath();
        ctx.arc(p.sx, p.sy, rad, 0, Math.PI * 2);
        ctx.fill();
        if (isA || isB || isM) {
          ctx.strokeStyle = "#FFFFFF";
          ctx.lineWidth = 1.6;
          ctx.stroke();
        }

        // Crisp non-cluttered role labels
        const tags = [];
        if (isA) tags.push(`a=${sw.a}`);
        if (isB) tags.push(`b=${fr.b}`);
        if (isM) tags.push(`m=${sw.m}`);
        if (isPred) tags.push(`ŷ=${fr.pred}`);
        if (tags.length > 0) {
          ctx.font = "600 10px 'JetBrains Mono', monospace";
          ctx.fillStyle = isPred && !isOk ? C.crimson : isPred && fr.q ? C.violet : C.ink;
          ctx.textAlign = "left";
          ctx.fillText(tags.join(" "), p.sx + rad + 5, p.sy + 3.5);
        } else if (p.idx % 10 === 0) {
          ctx.font = "9px 'JetBrains Mono', monospace";
          ctx.fillStyle = C.faint;
          ctx.textAlign = "left";
          ctx.fillText(String(p.idx), p.sx + 5, p.sy + 3);
        }
      });

      // Top-left live status badge inside canvas (red ONLY on error!)
      const badgeText = isOk
        ? `${sw.a}+${fr.b} ≡ ${fr.y} (mod ${sw.m}) · ${fr.q ? "WRAPPED (−m) ✓" : "NO-WRAP ✓"}`
        : `${sw.a}+${fr.b} mod ${sw.m} = ${fr.y} · ŷ=${fr.pred} ✗ ERR`;
      ctx.font = "600 10.5px 'JetBrains Mono', monospace";
      const bw = ctx.measureText(badgeText).width + 16;
      ctx.fillStyle = !isOk
        ? "rgba(255,228,230,0.94)"
        : fr.q
          ? "rgba(237,233,254,0.94)"
          : "rgba(230,244,241,0.94)";
      ctx.strokeStyle = !isOk ? C.crimson : fr.q ? C.violet : C.teal;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(10, 10, bw, 22, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = !isOk ? C.crimson : fr.q ? C.violet : C.teal;
      ctx.textAlign = "left";
      ctx.fillText(badgeText, 18, 24.5);

      // Legend footer
      ctx.font = "9.5px 'JetBrains Mono', monospace";
      ctx.fillStyle = C.muted;
      ctx.textAlign = "left";
      ctx.fillText("Ring=ŷ: Teal=no-wrap ✓ · Violet=wrapped ✓ · Red=error ✗", 10, H - 9);
    }

    let gatePlotBox = { l: 42, r: 16, w: 360 };

    function drawReadout() {
      const sw = curSweep();
      const md = curMode();
      const frames = md.frames;
      const fr = frames[stepB];
      const W = 420,
        H = 365;
      const ctx = setupCanvas(canvasReadout, W, H);
      ctx.fillStyle = C.paper;
      ctx.fillRect(0, 0, W, H);

      const padL = 42,
        padR = 16;
      const pw = W - padL - padR;
      gatePlotBox = { l: padL, r: padR, w: pw };

      // ---- TOP SUBPLOT: Two-bank MLP branch switch across b = 0..m-1 ----
      const topT = 22,
        topH = 136;
      const intactFrames = sw.modes.intact.frames;
      const maxG = Math.max(
        1,
        ...intactFrames.map((f) => Math.max(f.nw, f.wr))
      ) * 1.12;
      const xB = (b) => padL + (b / Math.max(1, sw.m - 1)) * pw;
      const yG = (v) => topT + topH * (1 - v / maxG);

      // Section subtitle
      ctx.font = "600 9.5px 'JetBrains Mono', monospace";
      ctx.fillStyle = C.muted;
      ctx.textAlign = "left";
      ctx.fillText("MLP BRANCH GATES (click curve to scrub b)", padL, 13);

      // Horizontal gridlines
      ctx.strokeStyle = "#EAE5DA";
      ctx.lineWidth = 1;
      ctx.font = "9px 'JetBrains Mono', monospace";
      ctx.textAlign = "right";
      [0, 0.5, 1].forEach((f) => {
        const y = topT + topH * (1 - f);
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(W - padR, y);
        ctx.stroke();
        ctx.fillStyle = C.faint;
        ctx.fillText(Math.round(maxG * f).toString(), padL - 5, y + 3);
      });

      // Exact wrap crossing line b = m - a
      const crossB = sw.m - sw.a;
      const xCross = xB(crossB);
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = C.amber;
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.moveTo(xCross, topT);
      ctx.lineTo(xCross, topT + topH);
      ctx.stroke();
      ctx.restore();
      ctx.font = "600 9px 'JetBrains Mono', monospace";
      ctx.fillStyle = C.amber;
      ctx.textAlign = "center";
      ctx.fillText(`a+b=${sw.m}`, xCross, topT + topH + 12);

      // Plot No-Wrap (teal) and Wrap (violet) gate curves
      [
        ["nw", C.teal, "rgba(15,118,110,0.10)"],
        ["wr", C.violet, "rgba(109,40,217,0.10)"],
      ].forEach(([field, stroke, fill]) => {
        ctx.beginPath();
        frames.forEach((f, idx) => {
          const x = xB(f.b),
            y = yG(f[field]);
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.lineTo(xB(sw.m - 1), topT + topH);
        ctx.lineTo(xB(0), topT + topH);
        ctx.closePath();
        ctx.fillStyle = fill;
        ctx.fill();
      });

      // Live playhead cursor at stepB
      const xCur = xB(stepB);
      ctx.strokeStyle = "rgba(26,25,24,0.35)";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(xCur, topT);
      ctx.lineTo(xCur, topT + topH);
      ctx.stroke();
      [
        [fr.nw, C.teal],
        [fr.wr, C.violet],
      ].forEach(([val, col]) => {
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(xCur, yG(val), 4.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#FFFFFF";
        ctx.lineWidth = 1.4;
        ctx.stroke();
      });

      // Legend top-right
      ctx.font = "9.5px 'JetBrains Mono', monospace";
      ctx.textAlign = "right";
      ctx.fillStyle = C.teal;
      ctx.fillText("● No-wrap (44)", W - padR - 84, topT + 10);
      ctx.fillStyle = C.violet;
      ctx.fillText("● Wrap (44)", W - padR, topT + 10);

      // ---- BOTTOM SUBPLOT: Live Softmax Probability Wave over y = 0..m-1 ----
      const botT = 198,
        botH = 132;
      ctx.font = "600 9.5px 'JetBrains Mono', monospace";
      ctx.fillStyle = C.muted;
      ctx.textAlign = "left";
      ctx.fillText(`SOFTMAX PROBABILITY WAVE p(y | ${sw.a}, ${fr.b}, ${sw.m})`, padL, botT - 8);

      const isOk = fr.pred === fr.y;
      ctx.textAlign = "right";
      ctx.fillStyle = isOk ? (fr.q ? C.violet : C.teal) : C.crimson;
      ctx.fillText(
        isOk ? `✓ ŷ=${fr.pred} (${Math.round(fr.p_max * 100)}%)` : `✗ ŷ=${fr.pred} (true ${fr.y})`,
        W - padR,
        botT - 8
      );

      ctx.strokeStyle = "#EAE5DA";
      ctx.lineWidth = 1;
      ctx.font = "9px 'JetBrains Mono', monospace";
      ctx.textAlign = "right";
      [0, 0.5, 1].forEach((v) => {
        const y = botT + botH * (1 - v);
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(W - padR, y);
        ctx.stroke();
        ctx.fillStyle = C.faint;
        ctx.fillText(`${Math.round(v * 100)}%`, padL - 5, y + 3);
      });

      const barStep = pw / sw.m;
      const barW = Math.max(4, barStep * 0.72);
      for (let y = 0; y < sw.m; y++) {
        const p = fr.probs[y] || 0;
        const bx = padL + y * barStep + (barStep - barW) * 0.5;
        const bh = p * botH;
        const by = botT + botH - bh;
        if (y === fr.pred) {
          ctx.fillStyle = isOk ? (fr.q ? C.violet : C.teal) : C.crimson;
        } else if (y === fr.y) {
          ctx.fillStyle = "rgba(15,118,110,0.45)";
        } else {
          ctx.fillStyle = "#D8D2C6";
        }
        ctx.fillRect(bx, by, barW, bh);

        // True-answer chevron below x-axis
        const cx = bx + barW * 0.5;
        if (y === fr.y) {
          ctx.fillStyle = fr.q ? C.violet : C.teal;
          ctx.beginPath();
          ctx.moveTo(cx, botT + botH + 3);
          ctx.lineTo(cx - 4, botT + botH + 9);
          ctx.lineTo(cx + 4, botT + botH + 9);
          ctx.closePath();
          ctx.fill();
        }
        if (y === 0 || y === sw.m - 1 || y % 5 === 0 || y === fr.y) {
          ctx.fillStyle = y === fr.y ? C.ink : C.faint;
          ctx.font =
            y === fr.y ? "600 9.5px 'JetBrains Mono', monospace" : "8.5px 'JetBrains Mono', monospace";
          ctx.textAlign = "center";
          ctx.fillText(String(y), cx, botT + botH + 20);
        }
      }
      ctx.font = "9px 'JetBrains Mono', monospace";
      ctx.fillStyle = C.muted;
      ctx.textAlign = "center";
      ctx.fillText("Answer residue y (▲ marks true (a+b) mod m)", padL + pw * 0.5, H - 4);
    }

    function updateMeta() {
      const sw = curSweep();
      const md = curMode();
      const fr = md.frames[stepB];
      bLabel.textContent = `b = ${stepB}`;
      bSlider.value = String(stepB);

      leftTitle.innerHTML = `<span>3-D Vernier Corkscrew W_E (0..35)</span><span>Unseen prime m=${sw.m}</span>`;
      rightTitle.innerHTML = `<span>Branch Switch & Logits</span><span>${
        modeMeta.find((x) => x[0] === modeKey)[1]
      }</span>`;

      const isOk = fr.pred === fr.y;
      stats.innerHTML = "";
      [
        ["Prompt & Branch", `${sw.a}+${fr.b} mod ${sw.m} = ${fr.y}`],
        ["Prediction", `${fr.pred} (${Math.round(fr.p_max * 100)}%) ${isOk ? "✓" : "✗"}`],
        ["Gate Mean (NW / WR)", `${fr.nw.toFixed(1)} / ${fr.wr.toFixed(1)}`],
        ["Sweep Acc (q0 / q1)", `${pct(md.acc_q0)} / ${pct(md.acc_q1)}`],
      ].forEach(([lbl, val]) => {
        stats.appendChild(
          el("div", { class: "viz-stat" }, [
            el("div", { class: "viz-stat-label", text: lbl }),
            el("div", { class: "viz-stat-val", text: val }),
          ])
        );
      });
    }

    function drawAll() {
      updateMeta();
      draw3D();
      drawReadout();
    }

    // 3-D drag rotation
    canvas3d.addEventListener("pointerdown", (e) => {
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
      canvas3d.setPointerCapture(e.pointerId);
    });
    canvas3d.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      yaw += (e.clientX - lastX) * 0.011;
      pitch = Math.max(-1.1, Math.min(1.1, pitch + (e.clientY - lastY) * 0.009));
      lastX = e.clientX;
      lastY = e.clientY;
      draw3D();
    });
    canvas3d.addEventListener("pointerup", () => {
      dragging = false;
    });

    // Click on gate curve to scrub b directly
    canvasReadout.addEventListener("pointerdown", (e) => {
      const rect = canvasReadout.getBoundingClientRect();
      const mx = ((e.clientX - rect.left) / rect.width) * 420;
      const sw = curSweep();
      const frac = Math.max(0, Math.min(1, (mx - gatePlotBox.l) / gatePlotBox.w));
      playing = false;
      playBtn.textContent = "Play";
      playBtn.classList.remove("is-active");
      stepB = Math.round(frac * (sw.m - 1));
      drawAll();
    });

    function anim(ts) {
      if (!document.body.contains(canvas3d)) return;
      if (!dragging) {
        yaw += 0.0022;
      }
      if (playing && ts - lastTick > 460) {
        lastTick = ts;
        stepB = (stepB + 1) % curSweep().m;
        drawAll();
      } else if (!dragging) {
        draw3D();
      }
      requestAnimationFrame(anim);
    }

    drawAll();
    requestAnimationFrame(anim);
  }

  // =========================================================================
  // 6B. CAUSAL SURGERY, MULTI-HARMONIC GEARBOX & ANALOG EXTRAPOLATION (Note 06)
  // =========================================================================

  function renderHelixSurgeryHarmonics(stage, data) {
    let tab = "surgery";
    let seedKey = "var_add_L1_s1";

    const controls = el("div", { class: "viz-controls" });
    const tabs = el("div", { class: "viz-tabs" });
    const tabBtns = {};
    [
      ["surgery", "Causal Surgery & Gearbox"],
      ["analog", "Analog Interpolation & OOV Tradeoff"],
    ].forEach(([id, label]) => {
      const b = el("button", {
        class: `viz-tab ${id === tab ? "is-active" : ""}`,
        text: label,
        onClick: () => {
          tab = id;
          Object.entries(tabBtns).forEach(([k, btn]) => btn.classList.toggle("is-active", k === tab));
          renderBody();
        },
      });
      tabBtns[id] = b;
      tabs.appendChild(b);
    });

    const seedPills = el("div", { class: "viz-pills" });
    const seedBtns = {};
    [
      ["var_add_L1_s1", "s1 (T*=41.2)"],
      ["var_add_L1_s3", "s3 (T*=72.0)"],
      ["var_add_L1_s2", "s2 (T*=72.0)"],
    ].forEach(([k, label]) => {
      const b = el("button", {
        class: `viz-pill ${k === seedKey ? "is-active" : ""}`,
        text: label,
        onClick: () => {
          seedKey = k;
          Object.entries(seedBtns).forEach(([sk, btn]) =>
            btn.classList.toggle("is-active", sk === seedKey)
          );
          if (tab === "surgery") renderBody();
        },
      });
      seedBtns[k] = b;
      seedPills.appendChild(b);
    });

    controls.append(tabs, seedPills);
    const body = el("div");
    stage.innerHTML = "";
    stage.append(controls, body);

    function renderBody() {
      body.innerHTML = "";
      seedPills.style.display = tab === "surgery" ? "flex" : "none";
      if (tab === "surgery") renderSurgeryTab();
      else renderAnalogTab();
    }

    function renderSurgeryTab() {
      const sd = data.seeds[seedKey];
      const leftPanel = el("div", { class: "viz-panel" });
      leftPanel.appendChild(
        el("div", {
          class: "viz-panel-title",
          html: `<span>Unseen-Prime Surgery (${seedKey})</span><span>Teal=q0 · Violet=q1</span>`,
        })
      );
      const surgCanvas = el("canvas", { class: "viz-canvas" });
      leftPanel.appendChild(surgCanvas);

      const rightPanel = el("div", { class: "viz-panel" });
      rightPanel.appendChild(
        el("div", {
          class: "viz-panel-title",
          html: `<span>Multi-Harmonic Gearbox @ T*=${sd.dominant_period.toFixed(1)}</span><span>W_E vs W_U & MLP</span>`,
        })
      );
      const gearCanvas = el("canvas", { class: "viz-canvas" });
      rightPanel.appendChild(gearCanvas);

      body.appendChild(el("div", { class: "viz-split-even" }, [leftPanel, rightPanel]));

      // Left: horizontal grouped bar chart of causal surgery (q0 vs q1 exact acc)
      const W = 420,
        H = 315;
      const ctx = setupCanvas(surgCanvas, W, H);
      ctx.fillStyle = C.paper;
      ctx.fillRect(0, 0, W, H);
      const pad = { l: 138, r: 22, t: 14, b: 30 };
      const pw = W - pad.l - pad.r,
        ph = H - pad.t - pad.b;

      ctx.strokeStyle = "#EAE5DA";
      ctx.font = "9.5px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      [0, 0.25, 0.5, 0.75, 1.0].forEach((v) => {
        const x = pad.l + v * pw;
        ctx.beginPath();
        ctx.moveTo(x, pad.t);
        ctx.lineTo(x, pad.t + ph);
        ctx.stroke();
        ctx.fillStyle = C.faint;
        ctx.fillText(`${Math.round(v * 100)}%`, x, H - 14);
      });

      const rows = sd.surgery;
      const rowH = ph / rows.length;
      const bh = Math.min(10, rowH * 0.34);
      rows.forEach((r, i) => {
        const cy = pad.t + (i + 0.5) * rowH;
        // q0 bar (teal)
        ctx.fillStyle = C.teal;
        ctx.fillRect(pad.l, cy - bh - 1, r.exact_q0 * pw, bh);
        // q1 bar (violet)
        ctx.fillStyle = C.violet;
        ctx.fillRect(pad.l, cy + 1, r.exact_q1 * pw, bh);

        ctx.fillStyle = i <= 2 ? C.ink : C.muted;
        ctx.font = i <= 2 ? "600 10px 'Inter', sans-serif" : "10px 'Inter', sans-serif";
        ctx.textAlign = "right";
        ctx.fillText(r.short, pad.l - 8, cy + 3.5);
      });
      ctx.font = "9.5px 'JetBrains Mono', monospace";
      ctx.fillStyle = C.muted;
      ctx.textAlign = "center";
      ctx.fillText("Exact unseen-prime acc: No-wrap (q=0) vs Wrap (q=1)", pad.l + pw * 0.5, H - 2);

      // Right: top = W_E vs W_U harmonic R² (H1..H4); bottom = attn_out -> mlp_out probe R²
      const gctx = setupCanvas(gearCanvas, W, H);
      gctx.fillStyle = C.paper;
      gctx.fillRect(0, 0, W, H);

      // Upper mini-plot: W_E vs W_U cumulative variance across H1..H4
      const gpL = 44,
        gpR = 16,
        gpW = W - gpL - gpR;
      const tT = 18,
        tH = 112;
      gctx.font = "600 9.5px 'JetBrains Mono', monospace";
      gctx.fillStyle = C.muted;
      gctx.textAlign = "left";
      gctx.fillText("CUMULATIVE HELIX R²: INPUT W_E vs OUTPUT W_U", gpL, 11);

      gctx.strokeStyle = "#EAE5DA";
      gctx.font = "9px 'JetBrains Mono', monospace";
      gctx.textAlign = "right";
      [0, 0.5, 1.0].forEach((v) => {
        const y = tT + tH * (1 - v);
        gctx.beginPath();
        gctx.moveTo(gpL, y);
        gctx.lineTo(W - gpR, y);
        gctx.stroke();
        gctx.fillStyle = C.faint;
        gctx.fillText(`${Math.round(v * 100)}%`, gpL - 5, y + 3);
      });

      const hLabels = ["H1", "H1..2", "H1..3", "H1..4"];
      const stepG = gpW / 4;
      for (let i = 0; i < 4; i++) {
        const gx = gpL + i * stepG;
        const bw = stepG * 0.30;
        const ve = sd.harmonics_we[i];
        const vu = sd.harmonics_wu[i];
        gctx.fillStyle = C.teal;
        gctx.fillRect(gx + stepG * 0.16, tT + tH * (1 - ve), bw, ve * tH);
        gctx.fillStyle = C.violet;
        gctx.fillRect(gx + stepG * 0.52, tT + tH * (1 - vu), bw, vu * tH);

        gctx.font = "9px 'JetBrains Mono', monospace";
        gctx.textAlign = "center";
        gctx.fillStyle = C.teal;
        gctx.fillText(`${Math.round(ve * 100)}%`, gx + stepG * 0.16 + bw / 2, tT + tH * (1 - ve) - 3);
        gctx.fillStyle = C.violet;
        gctx.fillText(`${Math.round(vu * 100)}%`, gx + stepG * 0.52 + bw / 2, tT + tH * (1 - vu) - 3);
        gctx.fillStyle = C.muted;
        gctx.fillText(hLabels[i], gx + stepG * 0.5, tT + tH + 12);
      }

      // Lower mini-plot: attn_out (stone) vs mlp_out (teal) linear probe R²
      const bT = 168,
        bH = 114;
      gctx.font = "600 9.5px 'JetBrains Mono', monospace";
      gctx.fillStyle = C.muted;
      gctx.textAlign = "left";
      gctx.fillText("LINEAR PROBE R²: ATTN_OUT (stone) → MLP_OUT (teal)", gpL, bT - 7);

      gctx.strokeStyle = "#EAE5DA";
      gctx.font = "9px 'JetBrains Mono', monospace";
      gctx.textAlign = "right";
      [0, 0.5, 1.0].forEach((v) => {
        const y = bT + bH * (1 - v);
        gctx.beginPath();
        gctx.moveTo(gpL, y);
        gctx.lineTo(W - gpR, y);
        gctx.stroke();
        gctx.fillStyle = C.faint;
        gctx.fillText(`${Math.round(v * 100)}%`, gpL - 5, y + 3);
      });

      const prKeys = [
        ["a_plus_b_lin", "a+b"],
        ["a_plus_b_minus_m_lin", "a+b-m"],
        ["wrap_bit_q", "wrap q"],
        ["y_lin", "y lin"],
        ["y_h1", "H1(y)"],
        ["y_h2", "H2(y)"],
        ["y_h3", "H3(y)"],
      ];
      const pStep = gpW / prKeys.length;
      prKeys.forEach(([pk, lbl], i) => {
        const [va, vm] = sd.stage_probes[pk];
        const gx = gpL + i * pStep;
        const bw = pStep * 0.34;
        gctx.fillStyle = "#CBC5B8";
        gctx.fillRect(gx + pStep * 0.12, bT + bH * (1 - va), bw, va * bH);
        gctx.fillStyle = pk.startsWith("y_") ? C.violet : C.teal;
        gctx.fillRect(gx + pStep * 0.52, bT + bH * (1 - vm), bw, vm * bH);
        gctx.font = "8.8px 'JetBrains Mono', monospace";
        gctx.fillStyle = C.muted;
        gctx.textAlign = "center";
        gctx.fillText(lbl, gx + pStep * 0.5, bT + bH + 13);
      });
    }

    function renderAnalogTab() {
      const leftPanel = el("div", { class: "viz-panel" });
      leftPanel.appendChild(
        el("div", {
          class: "viz-panel-title",
          html: `<span>Continuous Fractional Input (m=23 unseen, a=10)</span><span>MAE = ${data.analog_interp.mae_all} ticks</span>`,
        })
      );
      const analogCanvas = el("canvas", { class: "viz-canvas" });
      leftPanel.appendChild(analogCanvas);

      const rightPanel = el("div", { class: "viz-panel" });
      rightPanel.appendChild(
        el("div", {
          class: "viz-panel-title",
          html: `<span>Zero-Shot OOV Extrapolation (m = 35..43)</span><span>Loose vs Tight Coil</span>`,
        })
      );
      const oovCanvas = el("canvas", { class: "viz-canvas" });
      rightPanel.appendChild(oovCanvas);

      body.appendChild(el("div", { class: "viz-split-even" }, [leftPanel, rightPanel]));

      // Left: Continuous fractional sawtooth
      const W = 420,
        H = 290;
      const ctx = setupCanvas(analogCanvas, W, H);
      ctx.fillStyle = C.paper;
      ctx.fillRect(0, 0, W, H);
      const pad = { l: 42, r: 16, t: 18, b: 36 };
      const pw = W - pad.l - pad.r,
        ph = H - pad.t - pad.b;
      const ai = data.analog_interp;
      const xOf = (b) => pad.l + (b / 22) * pw;
      const yOf = (y) => pad.t + ph * (1 - y / 23);

      ctx.strokeStyle = "#EAE5DA";
      ctx.font = "9.5px 'JetBrains Mono', monospace";
      ctx.textAlign = "right";
      [0, 5, 10, 15, 20].forEach((v) => {
        const y = yOf(v);
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(W - pad.r, y);
        ctx.stroke();
        ctx.fillStyle = C.faint;
        ctx.fillText(String(v), pad.l - 5, y + 3);
      });

      // Vertical wrap cliff line at b = 13
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = C.amber;
      ctx.beginPath();
      ctx.moveTo(xOf(13), pad.t);
      ctx.lineTo(xOf(13), pad.t + ph);
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = C.amber;
      ctx.textAlign = "left";
      ctx.fillText("wrap b=13", xOf(13) + 4, pad.t + 12);

      // True continuous sawtooth (split at wrap discontinuity)
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = "#8C867A";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ai.b.forEach((bv, idx) => {
        const x = xOf(bv),
          y = yOf(ai.true_y[idx]);
        if (idx === 0 || Math.abs(ai.true_y[idx] - ai.true_y[idx - 1]) > 10) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();

      // Model real circular expectation E_circ[y]
      ai.b.forEach((bv, idx) => {
        const isHalf = Math.abs((bv % 1) - 0.5) < 0.05;
        ctx.fillStyle = isHalf ? C.crimson : C.teal;
        ctx.beginPath();
        ctx.arc(xOf(bv), yOf(ai.pred_y[idx]), isHalf ? 3.2 : 2.1, 0, Math.PI * 2);
        ctx.fill();
      });

      ctx.fillStyle = C.muted;
      ctx.textAlign = "center";
      [0, 5, 10, 15, 20].forEach((bv) => ctx.fillText(String(bv), xOf(bv), H - 17));
      ctx.fillText("Fractional b (0.25 steps; crimson = half-integers)", pad.l + pw / 2, H - 4);

      // Right: OOV extrapolation curve (s2 T*=72 vs s1 T*=41.2, ±1 accuracy)
      const octx = setupCanvas(oovCanvas, W, H);
      octx.fillStyle = C.paper;
      octx.fillRect(0, 0, W, H);
      const s1 = data.seeds.var_add_L1_s1.oov_curve;
      const s2 = data.seeds.var_add_L1_s2.oov_curve;
      const ms = s1.map((r) => r.m);
      const xM = (i) => pad.l + (i / (ms.length - 1)) * pw;
      const yA = (v) => pad.t + ph * (1 - v);

      octx.strokeStyle = "#EAE5DA";
      octx.font = "9.5px 'JetBrains Mono', monospace";
      octx.textAlign = "right";
      [0, 0.25, 0.5, 0.75, 1.0].forEach((v) => {
        const y = yA(v);
        octx.beginPath();
        octx.moveTo(pad.l, y);
        octx.lineTo(W - pad.r, y);
        octx.stroke();
        octx.fillStyle = C.faint;
        octx.fillText(`${Math.round(v * 100)}%`, pad.l - 5, y + 3);
      });

      // Vertical boundary at m=35 (max training modulus)
      const xTrainEdge = xM(0) + (xM(1) - xM(0)) * 0.5;
      octx.save();
      octx.setLineDash([3, 3]);
      octx.strokeStyle = C.amber;
      octx.beginPath();
      octx.moveTo(xTrainEdge, pad.t);
      octx.lineTo(xTrainEdge, pad.t + ph);
      octx.stroke();
      octx.restore();
      octx.fillStyle = C.amber;
      octx.textAlign = "left";
      octx.fillText("OOV moduli →", xTrainEdge + 5, pad.t + 12);

      [
        [s2, C.teal, "s2 loose coil (T*=72): 92% ±1 @ m=36"],
        [s1, C.crimson, "s1 tight coil (T*=41.2): wraps @ m=36"],
      ].forEach(([arr, col]) => {
        octx.strokeStyle = col;
        octx.lineWidth = 2.1;
        octx.beginPath();
        arr.forEach((r, i) => {
          const x = xM(i),
            y = yA(r.pm1);
          if (i === 0) octx.moveTo(x, y);
          else octx.lineTo(x, y);
        });
        octx.stroke();
        arr.forEach((r, i) => {
          octx.fillStyle = col;
          octx.beginPath();
          octx.arc(xM(i), yA(r.pm1), 4, 0, Math.PI * 2);
          octx.fill();
        });
      });

      octx.font = "9.5px 'JetBrains Mono', monospace";
      octx.textAlign = "right";
      octx.fillStyle = C.teal;
      octx.fillText("● s2 loose coil (T*=72)", W - pad.r, pad.t + 28);
      octx.fillStyle = C.crimson;
      octx.fillText("● s1 tight coil (T*=41.2)", W - pad.r, pad.t + 42);

      octx.fillStyle = C.muted;
      octx.textAlign = "center";
      ms.forEach((m, i) => octx.fillText(String(m), xM(i), H - 17));
      octx.fillText("Modulus m (analytical H1..3 continuation, ±1 acc)", pad.l + pw / 2, H - 4);
    }

    renderBody();
  }

  // =========================================================================
  // Registry & Bootloader
  // =========================================================================

  const RENDERERS = {
    "clocks-ablation": renderClocksAblation,
    "voronoi-bridge": renderVoronoiBridge,
    "fma-lanes": renderFmaLanes,
    "vernier-3d": renderVernier3D,
    "varmod-compare": renderVarmodCompare,
    "lwe-encoders": renderLweEncoders,
    "lwe-phase": renderLwePhase,
    "activation-migration": renderActivationMigration,
    "circuit-autopsy": renderCircuitAutopsy,
    "helix-circuit-player": renderHelixCircuitPlayer,
    "helix-surgery-harmonics": renderHelixSurgeryHarmonics,
  };

  const dataCache = new Map();
  function loadJSON(url) {
    if (!dataCache.has(url)) {
      dataCache.set(
        url,
        fetch(url).then((r) => {
          if (!r.ok) throw new Error(`HTTP ${r.status} loading ${url}`);
          return r.json();
        })
      );
    }
    return dataCache.get(url);
  }

  function boot() {
    document.querySelectorAll("figure.viz-figure[data-viz]").forEach((fig) => {
      const widget = fig.dataset.viz;
      const src = fig.dataset.src;
      const stage = fig.querySelector(".viz-stage");
      const fn = RENDERERS[widget];
      if (!fn || !src || !stage) return;
      loadJSON(src)
        .then((data) => fn(stage, data))
        .catch((err) => {
          stage.innerHTML = `<div class="viz-loading">Could not load figure data (${err.message}).</div>`;
        });
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
