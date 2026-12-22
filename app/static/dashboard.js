const el = (id) => document.getElementById(id);

const state = {
  live: true,
  timerId: null,
  windowMinutes: 60,
  selectedModel: "auto",
  showLatency: true,
  filter: "all",
  seriesPoints: [],
  recentRequests: [],
};

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function percent(value) {
  return `${(Number(value || 0) * 100).toFixed(1)}%`;
}

function money(value) {
  return `$${Number(value || 0).toFixed(4)}`;
}

function latency(value) {
  return `${Math.round(Number(value || 0))} ms`;
}

function shortTime(iso) {
  return new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function fullTime(iso) {
  return new Date(iso).toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function setTone(cardEl, tone) {
  cardEl.classList.remove("tone-good", "tone-warn", "tone-bad");
  if (tone) cardEl.classList.add(tone);
}

function setKpis(kpis) {
  const total = Number(kpis.total_requests || 0);
  const successRate = Number(kpis.success_rate || 0);
  const fallbackRate = Number(kpis.fallback_rate || 0);

  el("kpi-total").textContent = `${total}`;
  el("kpi-success").textContent = percent(successRate);
  el("kpi-p95").textContent = latency(kpis.p95_latency_ms);
  el("kpi-cache").textContent = percent(kpis.cache_hit_rate);
  el("kpi-fallback").textContent = percent(fallbackRate);
  el("kpi-cost").textContent = money(kpis.cost_usd);

  if (total === 0) {
    setTone(el("card-success"), null);
    setTone(el("card-fallback"), null);
  } else {
    setTone(
      el("card-success"),
      successRate >= 0.95 ? "tone-good" : successRate >= 0.8 ? "tone-warn" : "tone-bad"
    );
    setTone(
      el("card-fallback"),
      fallbackRate === 0 ? "tone-good" : fallbackRate <= 0.25 ? "tone-warn" : "tone-bad"
    );
  }
}

function setProviders(rows) {
  const body = el("providers-table");
  el("providers-count").textContent = `${rows.length}`;
  if (!rows.length) {
    body.innerHTML = '<tr><td colspan="6" class="empty-cell">Нет данных за выбранное окно</td></tr>';
    return;
  }

  body.innerHTML = rows
    .map((row) => {
      const reqs = Number(row.requests || 0);
      const errs = Number(row.errors || 0);
      const errRate = reqs > 0 ? errs / reqs : 0;
      const errPct = (errRate * 100).toFixed(1);
      const fillColor =
        errRate === 0 ? "#10b981" : errRate < 0.25 ? "#f59e0b" : "#f43f5e";

      return `
        <tr>
          <td><strong>${escapeHtml(row.provider)}</strong></td>
          <td class="num mono">${reqs}</td>
          <td class="num mono">${errs}</td>
          <td>
            <div class="rate-cell">
              <div class="rate-track">
                <div class="rate-fill" style="width:${Math.min(100, Math.round(errRate * 100))}%;background:${fillColor}"></div>
              </div>
              <span class="mono" style="color:${fillColor}">${errPct}%</span>
            </div>
          </td>
          <td class="num mono">${latency(row.avg_latency_ms)}</td>
          <td class="num mono">${money(row.cost_usd)}</td>
        </tr>`;
    })
    .join("");
}

function setFailures(items) {
  const list = el("failures-list");
  el("failures-count").textContent = `${items.length}`;
  if (!items.length) {
    list.innerHTML = '<li class="empty-cell">Ошибок за последнее время нет</li>';
    return;
  }

  list.innerHTML = items
    .map(
      (item) => `
      <li class="failure-item">
        <div class="failure-top">
          <strong>${escapeHtml(item.provider)}/${escapeHtml(item.model)}</strong>
          <span class="failure-time mono">${fullTime(item.timestamp)} · ${latency(item.latency_ms)}</span>
        </div>
        <div class="failure-msg">${escapeHtml(item.error || "unknown error")}</div>
      </li>`
    )
    .join("");
}

function renderRecentRequests() {
  const body = el("requests-table");
  const filtered = state.recentRequests.filter((item) => {
    if (state.filter === "ok") return item.status === "ok";
    if (state.filter === "error") return item.status === "error";
    if (state.filter === "cached") return item.cached;
    if (state.filter === "fallback") return item.fallback_used;
    return true;
  });

  el("requests-count").textContent = `${filtered.length}`;

  if (!filtered.length) {
    body.innerHTML = '<tr><td colspan="6" class="empty-cell">Нет запросов по выбранному фильтру</td></tr>';
    return;
  }

  body.innerHTML = filtered
    .map((item) => {
      const badges = [];
      if (item.status === "error") {
        badges.push('<span class="badge badge-danger">ERROR</span>');
      } else {
        badges.push('<span class="badge badge-ok">OK</span>');
      }
      if (item.fallback_used) {
        badges.push('<span class="badge badge-warn">FALLBACK</span>');
      }
      if (item.cached) {
        badges.push('<span class="badge badge-info">CACHED</span>');
      }

      const tokens = `${item.prompt_tokens || 0} / ${item.completion_tokens || 0}`;
      return `
        <tr>
          <td class="mono muted">${fullTime(item.timestamp)}</td>
          <td><strong>${escapeHtml(item.provider)}</strong> <span class="muted">/ ${escapeHtml(item.model)}</span></td>
          <td><div class="status-stack">${badges.join("")}</div></td>
          <td class="num mono muted">${tokens}</td>
          <td class="num mono">${latency(item.latency_ms)}</td>
          <td class="num mono">${money(item.cost_usd)}</td>
        </tr>`;
    })
    .join("");
}

function renderChart(points) {
  const svg = el("traffic-svg");
  const empty = el("chart-empty");
  const tooltip = el("chart-tooltip");
  tooltip.classList.add("hidden");

  if (!points.length) {
    svg.innerHTML = "";
    empty.classList.remove("hidden");
    return;
  }
  empty.classList.add("hidden");

  const W = 960;
  const H = 240;
  const pad = { top: 18, right: 58, bottom: 30, left: 42 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const maxReq = Math.max(...points.map((p) => Number(p.requests || 0)), 1);
  const maxLat = Math.max(...points.map((p) => Number(p.p95_latency_ms || 0)), 1);

  const step = plotW / Math.max(points.length, 1);
  const barW = Math.min(30, Math.max(7, step * 0.36));

  let html = `
    <defs>
      <linearGradient id="latArea" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.22"/>
        <stop offset="100%" stop-color="#38bdf8" stop-opacity="0"/>
      </linearGradient>
    </defs>
  `;

  // Horizontal gridlines & unique Y labels (avoids duplicate 0/1 ticks on low counts)
  const ticks = Math.min(4, maxReq);
  for (let i = 0; i <= ticks; i++) {
    const ratio = ticks === 0 ? 0 : i / ticks;
    const y = pad.top + plotH - ratio * plotH;
    const reqVal = Math.round(maxReq * ratio);
    html += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="${i === 0 ? "rgba(148,163,184,0.22)" : "rgba(148,163,184,0.10)"}" stroke-dasharray="${i === 0 ? "0" : "3 4"}" />`;
    html += `<text x="${pad.left - 9}" y="${y + 4}" text-anchor="end" fill="#94a3b8" font-size="11" font-family="JetBrains Mono, monospace">${reqVal}</text>`;
    if (state.showLatency) {
      const latVal = Math.round(maxLat * ratio);
      html += `<text x="${W - pad.right + 9}" y="${y + 4}" text-anchor="start" fill="#38bdf8" opacity="0.9" font-size="10.5" font-family="JetBrains Mono, monospace">${latVal}ms</text>`;
    }
  }

  // Bars + X labels
  const labelEvery = Math.max(1, Math.ceil(points.length / 8));
  const latCoords = [];

  points.forEach((p, idx) => {
    const cx = pad.left + step * idx + step / 2;
    const req = Number(p.requests || 0);
    const err = Number(p.errors || 0);
    const ok = Math.max(0, req - err);
    const lat = Number(p.p95_latency_ms || 0);

    const totalH = (req / maxReq) * plotH;
    const errH = (err / maxReq) * plotH;
    const okH = Math.max(0, totalH - errH);

    const x = cx - barW / 2;
    const errY = pad.top + plotH - errH;
    const okY = errY - okH;

    if (ok > 0) {
      html += `<rect x="${x}" y="${okY}" width="${barW}" height="${Math.max(2, okH)}" rx="4" fill="#10b981" />`;
    }
    if (err > 0) {
      html += `<rect x="${x}" y="${errY}" width="${barW}" height="${Math.max(3, errH)}" rx="4" fill="#f43f5e" />`;
    }

    const latY = pad.top + plotH - (lat / maxLat) * plotH;
    latCoords.push({ x: cx, y: latY });

    if (idx % labelEvery === 0 || idx === points.length - 1) {
      html += `<text x="${cx}" y="${H - 8}" text-anchor="middle" fill="#94a3b8" font-size="11" font-family="JetBrains Mono, monospace">${shortTime(p.bucket_start)}</text>`;
    }
  });

  // P95 Latency subtle area + line overlay
  if (state.showLatency && latCoords.length > 0) {
    if (latCoords.length > 1) {
      const baseY = (pad.top + plotH).toFixed(1);
      const poly = latCoords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
      const area = `${latCoords[0].x.toFixed(1)},${baseY} ${poly} ${latCoords[latCoords.length - 1].x.toFixed(1)},${baseY}`;
      html += `<polygon points="${area}" fill="url(#latArea)" />`;
      html += `<polyline points="${poly}" fill="none" stroke="#38bdf8" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" />`;
    }
    latCoords.forEach((c) => {
      html += `<circle cx="${c.x.toFixed(1)}" cy="${c.y.toFixed(1)}" r="3.5" fill="#171b24" stroke="#38bdf8" stroke-width="2" />`;
    });
  }

  // Hover columns
  points.forEach((p, idx) => {
    const colX = pad.left + step * idx;
    html += `<rect class="chart-hit" data-idx="${idx}" x="${colX}" y="${pad.top}" width="${step}" height="${plotH}" fill="transparent" style="cursor:crosshair" />`;
  });

  svg.innerHTML = html;

  svg.querySelectorAll(".chart-hit").forEach((rect) => {
    rect.addEventListener("mouseenter", (evt) => showTooltip(evt, Number(rect.dataset.idx)));
    rect.addEventListener("mousemove", (evt) => positionTooltip(evt));
    rect.addEventListener("mouseleave", () => tooltip.classList.add("hidden"));
  });
}

function showTooltip(evt, idx) {
  const p = state.seriesPoints[idx];
  if (!p) return;
  const tooltip = el("chart-tooltip");
  tooltip.innerHTML = `
    <div class="tt-time mono">${fullTime(p.bucket_start)}</div>
    <div class="tt-row"><span>Requests</span><strong class="mono">${p.requests}</strong></div>
    <div class="tt-row"><span>Errors</span><strong class="mono" style="color:${p.errors ? "#f43f5e" : "#10b981"}">${p.errors}</strong></div>
    <div class="tt-row"><span>Avg Latency</span><strong class="mono">${latency(p.avg_latency_ms)}</strong></div>
    <div class="tt-row"><span>P95 Latency</span><strong class="mono" style="color:#38bdf8">${latency(p.p95_latency_ms)}</strong></div>
  `;
  tooltip.classList.remove("hidden");
  positionTooltip(evt);
}

function positionTooltip(evt) {
  const stage = el("chart-stage");
  const tooltip = el("chart-tooltip");
  const rect = stage.getBoundingClientRect();
  const x = evt.clientX - rect.left;
  const y = evt.clientY - rect.top;
  const ttW = tooltip.offsetWidth || 170;
  const left = x + 16 + ttW > rect.width ? Math.max(8, x - ttW - 16) : x + 16;
  const top = Math.max(8, Math.min(rect.height - 110, y - 20));
  tooltip.style.left = `${left}px`;
  tooltip.style.top = `${top}px`;
}

async function loadDashboard() {
  const windowMinutes = state.windowMinutes;
  const bucketMinutes = windowMinutes <= 60 ? 2 : windowMinutes <= 180 ? 5 : 10;

  const [overviewRes, seriesRes, failuresRes, requestsRes] = await Promise.all([
    fetch(`/monitoring/overview?window_minutes=${windowMinutes}`),
    fetch(`/monitoring/timeseries?window_minutes=${windowMinutes}&bucket_minutes=${bucketMinutes}`),
    fetch("/monitoring/failures?limit=20"),
    fetch("/monitoring/requests?limit=30"),
  ]);

  if (!overviewRes.ok || !seriesRes.ok || !failuresRes.ok || !requestsRes.ok) {
    throw new Error("monitoring api unavailable");
  }

  const [overview, series, failures, requests] = await Promise.all([
    overviewRes.json(),
    seriesRes.json(),
    failuresRes.json(),
    requestsRes.json(),
  ]);

  state.seriesPoints = series.points || [];
  state.recentRequests = requests.items || [];

  setKpis(overview.kpis || {});
  setProviders(overview.providers || []);
  renderChart(state.seriesPoints);
  setFailures(failures.items || []);
  renderRecentRequests();
  el("updated-at").textContent = `Обновлено в ${new Date().toLocaleTimeString()}`;
}

async function safeLoad() {
  try {
    await loadDashboard();
  } catch {
    el("updated-at").textContent = "Ошибка загрузки мониторинга (проверьте PostgreSQL)";
  }
}

function startPolling() {
  stopPolling();
  state.timerId = setInterval(safeLoad, 15000);
}

function stopPolling() {
  if (state.timerId) {
    clearInterval(state.timerId);
    state.timerId = null;
  }
}

// Toolbar events
el("refresh").addEventListener("click", safeLoad);

// Custom time-window dropdown
const windowDropdown = el("window-dropdown");
const windowTrigger = el("window-trigger");
const windowMenu = el("window-menu");

function closeWindowMenu() {
  windowDropdown.classList.remove("open");
  windowMenu.classList.add("hidden");
  windowTrigger.setAttribute("aria-expanded", "false");
}

windowTrigger.addEventListener("click", (evt) => {
  evt.stopPropagation();
  const isOpen = !windowMenu.classList.contains("hidden");
  if (isOpen) {
    closeWindowMenu();
  } else {
    windowDropdown.classList.add("open");
    windowMenu.classList.remove("hidden");
    windowTrigger.setAttribute("aria-expanded", "true");
  }
});

windowMenu.addEventListener("click", (evt) => {
  const item = evt.target.closest(".dropdown-item");
  if (!item) return;
  state.windowMinutes = Number(item.dataset.value || 60);
  el("window-label").textContent = item.dataset.short || "1h";
  windowMenu.querySelectorAll(".dropdown-item").forEach((b) => b.classList.toggle("active", b === item));
  closeWindowMenu();
  safeLoad();
});

// Custom model dropdown (Playground)
const modelDropdown = el("model-dropdown");
const modelTrigger = el("model-trigger");
const modelMenu = el("model-menu");

function closeModelMenu() {
  modelDropdown.classList.remove("open");
  modelMenu.classList.add("hidden");
  modelTrigger.setAttribute("aria-expanded", "false");
}

modelTrigger.addEventListener("click", (evt) => {
  evt.stopPropagation();
  const isOpen = !modelMenu.classList.contains("hidden");
  closeWindowMenu();
  if (isOpen) {
    closeModelMenu();
  } else {
    modelDropdown.classList.add("open");
    modelMenu.classList.remove("hidden");
    modelTrigger.setAttribute("aria-expanded", "true");
  }
});

modelMenu.addEventListener("click", (evt) => {
  const item = evt.target.closest(".dropdown-item");
  if (!item) return;
  state.selectedModel = item.dataset.value || "auto";
  el("model-label").textContent = state.selectedModel;
  modelMenu.querySelectorAll(".dropdown-item").forEach((b) => b.classList.toggle("active", b === item));
  closeModelMenu();
});

document.addEventListener("click", (evt) => {
  if (!windowDropdown.contains(evt.target)) {
    closeWindowMenu();
  }
  if (!modelDropdown.contains(evt.target)) {
    closeModelMenu();
  }
});

el("toggle-live").addEventListener("click", () => {
  state.live = !state.live;
  const btn = el("toggle-live");
  btn.classList.toggle("is-live", state.live);
  el("live-label").textContent = state.live ? "Live" : "Paused";
  if (state.live) {
    safeLoad();
    startPolling();
  } else {
    stopPolling();
  }
});

el("toggle-latency").addEventListener("change", (evt) => {
  state.showLatency = evt.target.checked;
  el("legend-lat").classList.toggle("hidden", !state.showLatency);
  renderChart(state.seriesPoints);
});

// Request filter pills
el("request-filters").addEventListener("click", (evt) => {
  const btn = evt.target.closest(".filter-btn");
  if (!btn) return;
  state.filter = btn.dataset.filter || "all";
  el("request-filters")
    .querySelectorAll(".filter-btn")
    .forEach((b) => b.classList.toggle("active", b === btn));
  renderRecentRequests();
});

// Playground toggle & submit
el("toggle-playground").addEventListener("click", () => {
  const panel = el("playground-panel");
  panel.classList.toggle("hidden");
  if (!panel.classList.contains("hidden")) {
    el("pg-prompt").focus();
  }
});

el("close-playground").addEventListener("click", () => {
  el("playground-panel").classList.add("hidden");
});

el("playground-form").addEventListener("submit", async (evt) => {
  evt.preventDefault();
  const prompt = el("pg-prompt").value.trim();
  const model = state.selectedModel || "auto";
  if (!prompt) return;

  const sendBtn = el("pg-send");
  const resultBox = el("pg-result");
  sendBtn.disabled = true;
  sendBtn.textContent = "Отправка...";

  const t0 = performance.now();
  try {
    const res = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model,
        messages: [{ role: "user", content: prompt }],
      }),
    });
    const elapsed = Math.round(performance.now() - t0);
    const data = await res.json();

    resultBox.classList.remove("hidden");
    if (!res.ok) {
      el("pg-res-model").textContent = `HTTP ${res.status}`;
      el("pg-res-model").className = "badge badge-danger";
      el("pg-res-latency").textContent = `${elapsed} ms`;
      el("pg-res-tokens").textContent = "";
      el("pg-res-text").textContent = JSON.stringify(data, null, 2);
    } else {
      const usedModel = data.model || model;
      const content = data.choices?.[0]?.message?.content || "";
      const usage = data.usage || {};
      el("pg-res-model").textContent = usedModel;
      el("pg-res-model").className =
        usedModel === "safe-mode" ? "badge badge-warn" : "badge badge-ok";
      el("pg-res-latency").textContent = `${elapsed} ms`;
      el("pg-res-tokens").textContent = `tokens: ${usage.prompt_tokens ?? 0} in / ${usage.completion_tokens ?? 0} out`;
      el("pg-res-text").textContent = content;
    }

    // Refresh dashboard metrics after request finishes logging
    setTimeout(safeLoad, 350);
  } catch (err) {
    resultBox.classList.remove("hidden");
    el("pg-res-model").textContent = "Network Error";
    el("pg-res-model").className = "badge badge-danger";
    el("pg-res-latency").textContent = "";
    el("pg-res-tokens").textContent = "";
    el("pg-res-text").textContent = String(err);
  } finally {
    sendBtn.disabled = false;
    sendBtn.textContent = "Отправить";
  }
});

async function loadModels() {
  try {
    const res = await fetch("/v1/models");
    if (!res.ok) return;
    const payload = await res.json();
    const models = Array.isArray(payload.data) ? payload.data : [];
    const opts = [
      `<button type="button" class="dropdown-item ${state.selectedModel === "auto" ? "active" : ""}" data-value="auto"><span>auto</span><span class="mono muted">router</span></button>`,
    ];
    models.forEach((m) => {
      if (!m || !m.id) return;
      const owner = m.owned_by ? escapeHtml(m.owned_by) : "";
      const active = state.selectedModel === m.id ? "active" : "";
      opts.push(
        `<button type="button" class="dropdown-item ${active}" data-value="${escapeHtml(m.id)}"><span class="mono">${escapeHtml(m.id)}</span><span class="mono muted">${owner}</span></button>`
      );
    });
    modelMenu.innerHTML = opts.join("");
  } catch {
    // keep default "auto"
  }
}

// Initial load
loadModels();
safeLoad();
startPolling();
