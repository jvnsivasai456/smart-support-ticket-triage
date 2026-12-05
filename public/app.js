/* Smart Triage Helpdesk SPA Controller */

const state = {
  tickets: [],
  agents: [],
  selectedTicketId: null,
  urgencyFilter: "All",
  agentFilter: null,
  currentView: "inbox",
  searchTimer: null,
  charts: {},
};

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[ch]));
}

function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  setTimeout(() => el.classList.remove("show"), 2600);
}

/* ---------------- Navigation & Views ---------------- */

function switchView(viewName, btnEl) {
  state.currentView = viewName;
  document.querySelectorAll(".view-panel").forEach((v) => v.classList.remove("active"));
  document.getElementById("view-" + viewName).classList.add("active");

  document.querySelectorAll(".nav-item[data-view]").forEach((b) => b.classList.remove("active"));
  if (btnEl) btnEl.classList.add("active");

  const titles = {
    inbox: "Priority Triage Inbox",
    analytics: "Analytics & SciPy Hypothesis Testing",
    agents: "Support Agents & Workload Matrix",
  };
  document.getElementById("topbar-title").textContent = titles[viewName] || "Smart Triage";

  if (viewName === "analytics") loadAnalytics();
  if (viewName === "agents") loadAgentsView();
}

function applyQuickQueue(urgency, status) {
  state.urgencyFilter = urgency;
  state.agentFilter = null;
  document.getElementById("filter-status").value = status;
  document.querySelectorAll("#urgency-chips .chip").forEach((c) => {
    const label = c.textContent.toLowerCase();
    c.classList.toggle("active", urgency === "All" ? label === "all" : label.includes(urgency));
  });
  switchView("inbox", document.querySelector('.nav-item[data-view="inbox"]'));
  loadTickets();
}

/* ---------------- System Health ---------------- */

async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    const d = await res.json();
    document.getElementById("h-env").textContent = (d.environment || "local").toUpperCase();
    document.getElementById("h-total").textContent = (d.total_tickets ?? 0).toLocaleString();
    document.getElementById("h-ocr").textContent = d.ocr_available ? "Active" : "Standby";
    document.getElementById("pill-open").textContent = d.open_queue ?? 0;
    document.getElementById("pill-crit").textContent = d.critical_open ?? 0;
    document.getElementById("pill-resolved").textContent = d.resolved_tickets ?? 0;
    document.getElementById("pill-agents").textContent = d.active_agents ?? 0;
    const rOpen = document.getElementById("rib-open");
    if (rOpen) {
      rOpen.textContent = (d.open_queue ?? 0).toLocaleString();
      document.getElementById("rib-crit").textContent = (d.critical_open ?? 0).toLocaleString();
      document.getElementById("rib-res").textContent = (d.resolved_tickets ?? 0).toLocaleString();
    }
  } catch (err) {
    console.error("Health error:", err);
  }
}

/* ---------------- Priority Feed & Inspector ---------------- */

function setUrgencyFilter(urg, btn) {
  state.urgencyFilter = urg;
  document.querySelectorAll("#urgency-chips .chip").forEach((c) => c.classList.remove("active"));
  btn.classList.add("active");
  loadTickets();
}

function debouncedSearch() {
  clearTimeout(state.searchTimer);
  state.searchTimer = setTimeout(() => {
    if (state.currentView !== "inbox") {
      switchView("inbox", document.querySelector('.nav-item[data-view="inbox"]'));
    }
    loadTickets();
  }, 220);
}

async function loadTickets(selectId = null) {
  const cat = document.getElementById("filter-category").value;
  const st = document.getElementById("filter-status").value;
  const search = document.getElementById("global-search").value.trim();

  const params = new URLSearchParams({
    category: cat,
    urgency: state.urgencyFilter,
    status: st,
    limit: "80",
  });
  if (search) params.set("search", search);
  if (state.agentFilter) params.set("agent_id", String(state.agentFilter));

  const res = await fetch("/api/tickets?" + params.toString());
  const data = await res.json();

  state.tickets = data.tickets || [];
  state.agents = data.agents || [];

  // Populate category dropdown once
  const catSelect = document.getElementById("filter-category");
  if (catSelect.options.length === 1 && data.categories) {
    data.categories.forEach((c) => {
      const opt = document.createElement("option");
      opt.value = c;
      opt.textContent = c;
      catSelect.appendChild(opt);
    });
  }

  document.getElementById("feed-count").textContent = `${data.metrics.total_matches} matching tickets`;
  document.getElementById("feed-mean-prio").textContent = `Mean Score: ${data.metrics.mean_priority.toFixed(2)}`;
  const rPrio = document.getElementById("rib-prio");
  if (rPrio) rPrio.textContent = data.metrics.mean_priority.toFixed(2);

  renderFeed();

  const targetId = selectId || state.selectedTicketId || (state.tickets[0] && state.tickets[0].ticket_id);
  if (targetId && state.tickets.some((t) => t.ticket_id === targetId)) {
    selectTicket(targetId);
  } else if (state.tickets.length > 0) {
    selectTicket(state.tickets[0].ticket_id);
  } else {
    document.getElementById("inspector-pane").innerHTML = `
      <div style="margin:auto;text-align:center;color:var(--muted);">
        <h3>No Tickets Match Filters</h3>
        <p style="margin-top:6px;">Try clearing the search or urgency filter.</p>
      </div>`;
  }
}

function renderFeed() {
  const feedEl = document.getElementById("feed-list");
  if (!state.tickets.length) {
    feedEl.innerHTML = `<div style="padding:20px;color:var(--muted);">No tickets in this queue view.</div>`;
    return;
  }

  feedEl.innerHTML = state.tickets.map((t) => {
    const selected = t.ticket_id === state.selectedTicketId ? "selected" : "";
    const prio = Number(t.priority_score ?? 0).toFixed(1);
    const dupBadge = t.duplicate_of ? `<span class="badge b-dup">Dup #${t.duplicate_of}</span>` : "";
    return `
      <div class="feed-item urg-${esc(t.urgency)} ${selected}" data-id="${t.ticket_id}" onclick="selectTicket(${t.ticket_id})">
        <div class="feed-item-top">
          <span>#${t.ticket_id} · ${esc(t.category_name || "General")}</span>
          <span>${esc(t.agent_name || "Unassigned")}</span>
        </div>
        <div class="feed-item-title">${esc(t.subject)}</div>
        <div class="feed-item-badges">
          <span class="badge b-${esc(t.urgency)}">${esc(t.urgency).toUpperCase()}</span>
          <span class="badge b-prio">⚡ ${prio}</span>
          <span class="badge">${esc(t.status)}</span>
          ${dupBadge}
        </div>
      </div>
    `;
  }).join("");
}

async function selectTicket(ticketId) {
  state.selectedTicketId = ticketId;
  document.querySelectorAll(".feed-item").forEach((el) => {
    el.classList.toggle("selected", Number(el.dataset.id) === ticketId);
  });

  const pane = document.getElementById("inspector-pane");
  const res = await fetch("/api/tickets/" + ticketId);
  if (!res.ok) {
    pane.innerHTML = `<div class="panel-card">Could not load ticket #${ticketId}</div>`;
    return;
  }
  const t = await res.json();

  const sent = Number(t.sentiment_score ?? 0);
  const sentPct = Math.max(2, Math.min(98, ((sent + 1) / 2) * 100));
  const sentLabel = sent <= -0.05 ? "Negative" : sent >= 0.05 ? "Positive" : "Neutral";
  const prio = Number(t.priority_score ?? 0).toFixed(2);
  const ent = t.entities || {};

  const dupBanner = t.duplicate_of
    ? `<div class="panel-card" style="border-color:#ddd6fe;background:#f5f3ff;color:#5b21b6;">
         ⚠️ <strong>Duplicate Ticket:</strong> Linked to primary Ticket
         <span class="chat-ticket-link" onclick="jumpToTicket(${t.duplicate_of})">#${t.duplicate_of}</span>
       </div>`
    : "";

  const childDups = (t.child_duplicates || []).length
    ? `<div style="margin-top:12px;font-size:12px;color:var(--muted);">Linked child duplicates: ${t.child_duplicates
        .map((d) => `<span class="chat-ticket-link" onclick="jumpToTicket(${d.ticket_id})">#${d.ticket_id}</span>`)
        .join(", ")}</div>`
    : "";

  const agentOptions = [
    `<option value="0">Unassigned</option>`,
    ...state.agents.map((a) => `<option value="${a.agent_id}" ${a.agent_id === t.assigned_agent ? "selected" : ""}>${esc(a.name)} (${esc(a.department || "General")})</option>`),
  ].join("");

  pane.innerHTML = `
    <div class="inspector-header">
      <div>
        <div class="badges" style="display:flex;gap:8px;flex-wrap:wrap;">
          <span class="badge b-${esc(t.urgency)}">${esc(t.urgency).toUpperCase()}</span>
          <span class="badge b-prio">⚡ Priority ${prio}</span>
          <span class="badge">${esc(t.category_name || "General")}</span>
          <span class="badge">${esc(t.status)}</span>
        </div>
        <h1 class="inspector-title">#${t.ticket_id} — ${esc(t.subject)}</h1>
        <div class="inspector-meta">
          <span>👤 <strong>${esc(t.customer_email || "No email extracted")}</strong></span>
          <span>📦 Order: <strong>${esc(t.order_id || "None")}</strong></span>
          <span>🕒 Created: ${esc(t.created_at)}</span>
        </div>
      </div>
    </div>

    ${dupBanner}

    <div class="inspector-layout">
      <!-- Left Inspector Column -->
      <div style="display:flex;flex-direction:column;gap:16px;">
        <div class="panel-card">
          <h3>Customer Message</h3>
          <div class="message-box">${esc(t.body)}</div>
          ${childDups}
        </div>

        <div class="panel-card">
          <h3>🧠 NLP Entities &amp; Sentiment Analysis</h3>
          <div>
            <div style="display:flex;justify-content:space-between;font-size:12.5px;">
              <span>VADER Compound Polarity</span>
              <strong>${sent >= 0 ? "+" : ""}${sent.toFixed(4)} (${sentLabel})</strong>
            </div>
            <div class="sentiment-track"><div class="sentiment-pin" style="left:${sentPct}%;"></div></div>
          </div>

          <div class="entity-grid">
            <div class="entity-item">
              <div class="entity-label">Order IDs</div>
              <div class="entity-val">${esc((ent.order_ids || []).join(", ") || t.order_id || "None")}</div>
            </div>
            <div class="entity-item">
              <div class="entity-label">Emails Extracted</div>
              <div class="entity-val">${esc((ent.emails || []).join(", ") || t.customer_email || "None")}</div>
            </div>
            <div class="entity-item">
              <div class="entity-label">Currency Amounts</div>
              <div class="entity-val">${esc((ent.amounts || []).join(", ") || "None")}</div>
            </div>
            <div class="entity-item">
              <div class="entity-label">Dates Mentioned</div>
              <div class="entity-val">${esc((ent.dates || []).join(", ") || "None")}</div>
            </div>
          </div>
        </div>
      </div>

      <!-- Right Triage Actions Column -->
      <div class="panel-card">
        <h3>🛠️ Triage Controls</h3>

        <label style="font-size:12px;color:var(--muted);display:block;margin-bottom:6px;">Ticket Status</label>
        <div class="status-btn-row" id="ins-status-row">
          ${["open", "in_progress", "resolved", "closed"].map((st) => `
            <button type="button" class="status-opt ${t.status === st ? "active" : ""}" onclick="pickInspectorStatus('${st}', this)">
              ${st.replace("_", " ").toUpperCase()}
            </button>
          `).join("")}
        </div>

        <label style="font-size:12px;color:var(--muted);display:block;margin-bottom:4px;">Urgency Override (Recomputes Heap Priority)</label>
        <select id="ins-urgency" style="margin-bottom:12px;">
          ${["critical", "high", "medium", "low"].map((u) => `<option value="${u}" ${t.urgency === u ? "selected" : ""}>${u.toUpperCase()}</option>`).join("")}
        </select>

        <label style="font-size:12px;color:var(--muted);display:block;margin-bottom:4px;">Assigned Support Agent</label>
        <select id="ins-agent" style="margin-bottom:12px;">${agentOptions}</select>

        <label style="font-size:12px;color:var(--muted);display:block;margin-bottom:4px;">Resolution Note</label>
        <textarea id="ins-res-note" rows="3" placeholder="Add resolution summary or agent handoff notes…">${esc(t.resolution_note || "")}</textarea>

        <button class="btn" style="width:100%;margin-top:12px;" onclick="saveTicketChanges(${t.ticket_id})">💾 Save Triage Update</button>
      </div>
    </div>
  `;
  pane.dataset.pendingStatus = t.status;
}

function pickInspectorStatus(st, btn) {
  document.getElementById("inspector-pane").dataset.pendingStatus = st;
  document.querySelectorAll("#ins-status-row .status-opt").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
}

async function saveTicketChanges(ticketId) {
  const pane = document.getElementById("inspector-pane");
  const status = pane.dataset.pendingStatus;
  const urgency = document.getElementById("ins-urgency").value;
  const assigned_agent = Number(document.getElementById("ins-agent").value);
  const resolution_note = document.getElementById("ins-res-note").value;

  const res = await fetch("/api/tickets/" + ticketId, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ status, urgency, assigned_agent, resolution_note }),
  });

  if (res.ok) {
    showToast(`Ticket #${ticketId} updated`);
    await Promise.all([loadHealth(), loadTickets(ticketId)]);
  } else {
    showToast(`Failed to update ticket #${ticketId}`);
  }
}

async function jumpToTicket(ticketId) {
  document.getElementById("filter-status").value = "All";
  state.urgencyFilter = "All";
  document.querySelectorAll("#urgency-chips .chip").forEach((c, i) => c.classList.toggle("active", i === 0));
  switchView("inbox", document.querySelector('.nav-item[data-view="inbox"]'));
  await loadTickets(ticketId);
  selectTicket(ticketId);
}

/* ---------------- New Ticket Modal + Screenshot OCR ---------------- */

function openNewTicketModal() {
  document.getElementById("new-ticket-modal").classList.add("open");
  document.getElementById("nt-subject").focus();
}

function closeNewTicketModal() {
  document.getElementById("new-ticket-modal").classList.remove("open");
}

function updateFileLabel(input) {
  const lbl = document.getElementById("nt-drop-label");
  lbl.textContent = input.files.length ? `📎 Attached: ${input.files[0].name}` : "📷 Click to attach a PNG/JPG error screenshot";
}

async function submitNewTicket(e) {
  e.preventDefault();
  const btn = document.getElementById("nt-submit-btn");
  btn.disabled = true;
  btn.textContent = "⏳ Running AI Triage…";

  try {
    const fd = new FormData();
    fd.append("subject", document.getElementById("nt-subject").value.trim());
    fd.append("body", document.getElementById("nt-body").value.trim());
    const email = document.getElementById("nt-email").value.trim();
    const order = document.getElementById("nt-order").value.trim();
    if (email) fd.append("customer_email", email);
    if (order) fd.append("order_id", order);
    fd.append("category_name", document.getElementById("nt-category").value);
    fd.append("urgency", document.getElementById("nt-urgency").value);

    const fileInput = document.getElementById("nt-file");
    if (fileInput.files.length > 0) {
      fd.append("attachment", fileInput.files[0]);
    }

    const res = await fetch("/api/tickets/triage-upload", { method: "POST", body: fd });
    const result = await res.json();
    if (!res.ok) throw new Error(result.detail || "Triage failed");

    closeNewTicketModal();
    document.getElementById("triage-form").reset();
    updateFileLabel(fileInput);

    showToast(`Ticket #${result.ticket_id} triaged → ${result.category} (${result.urgency.toUpperCase()}, Score ${result.priority_score.toFixed(1)})`);
    await Promise.all([loadHealth(), loadTickets(result.ticket_id)]);
  } catch (err) {
    showToast("Error: " + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "⚡ Run Live Triage";
  }
}

/* ---------------- Slide-Out AI Copilot ---------------- */

function toggleCopilot(forceState = null) {
  const drawer = document.getElementById("copilot-drawer");
  const open = forceState !== null ? forceState : !drawer.classList.contains("open");
  drawer.classList.toggle("open", open);
  if (open) document.getElementById("copilot-input").focus();
}

function formatBotMessage(text) {
  return esc(text)
    .replace(/^###\s+(.+)$/gm, `<strong style="color:var(--accent);font-size:13.5px;">$1</strong>`)
    .replace(/\*\*(.+?)\*\*/g, `<strong>$1</strong>`)
    .replace(/\*(.+?)\*/g, `<em style="color:var(--muted);">$1</em>`)
    .replace(/`([^`]+)`/g, `<code style="background:var(--surface-2);padding:1px 5px;border-radius:4px;color:var(--accent);font-size:12px;border:1px solid var(--border);">$1</code>`)
    .replace(/#(\d{1,6})\b/g, `<span class="chat-ticket-link" onclick="jumpToTicket($1)">#$1</span>`);
}

function submitCopilotForm(e) {
  e.preventDefault();
  const inp = document.getElementById("copilot-input");
  const q = inp.value.trim();
  if (!q) return;
  inp.value = "";
  sendCopilotQuery(q);
}

async function sendCopilotQuery(query) {
  toggleCopilot(true);
  const box = document.getElementById("copilot-messages");
  box.innerHTML += `<div class="chat-bubble user">${esc(query)}</div>`;
  box.scrollTop = box.scrollHeight;

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query }),
    });
    const data = await res.json();
    box.innerHTML += `<div class="chat-bubble bot">${formatBotMessage(data.response_text || "No response")}</div>`;
  } catch (err) {
    box.innerHTML += `<div class="chat-bubble bot">Error: ${esc(err.message)}</div>`;
  }
  box.scrollTop = box.scrollHeight;
}

/* ---------------- Analytics & SciPy Stats ---------------- */

function renderChart(canvasId, type, labels, values, colors, horizontal = false) {
  if (typeof Chart === "undefined") return;
  if (state.charts[canvasId]) state.charts[canvasId].destroy();
  const ctx = document.getElementById(canvasId).getContext("2d");
  state.charts[canvasId] = new Chart(ctx, {
    type,
    data: {
      labels,
      datasets: [{
        data: values,
        backgroundColor: colors,
        borderColor: "#ffffff",
        borderWidth: type === "doughnut" ? 2 : 0,
        borderRadius: type === "bar" ? 6 : 0,
      }],
    },
    options: {
      indexAxis: horizontal ? "y" : "x",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: type === "doughnut", labels: { color: "#334155" } } },
      scales: type === "doughnut" ? {} : {
        x: { ticks: { color: "#64748b" }, grid: { color: "rgba(15, 23, 42, 0.06)" } },
        y: { ticks: { color: "#64748b" }, grid: { color: "rgba(15, 23, 42, 0.06)" } },
      },
    },
  });
}

async function loadAnalytics() {
  const res = await fetch("/api/analytics");
  const data = await res.json();
  const s = data.statistics || {};
  const d = data.distributions || {};
  const sent = d.sentiment || {};

  document.getElementById("analytics-kpis").innerHTML = `
    <div class="kpi-card"><div class="kpi-label">Total Analyzed</div><div class="kpi-val">${(s.total_tickets ?? 0).toLocaleString()}</div><div class="kpi-sub">Active dataset</div></div>
    <div class="kpi-card"><div class="kpi-label">Mean VADER Sentiment</div><div class="kpi-val">${(sent.overall_mean ?? 0).toFixed(4)}</div><div class="kpi-sub">Median: ${(sent.overall_median ?? 0).toFixed(4)}</div></div>
    <div class="kpi-card"><div class="kpi-label">Sentiment Range</div><div class="kpi-val">${(sent.overall_min ?? 0).toFixed(2)} to ${(sent.overall_max ?? 0).toFixed(2)}</div><div class="kpi-sub">Std Dev: ${(sent.overall_std ?? 0).toFixed(3)}</div></div>
    <div class="kpi-card"><div class="kpi-label">Chi² p-Value (Cat×Urg)</div><div class="kpi-val">${((s.chi_square_category_vs_urgency || {}).p_value ?? 1).toFixed(4)}</div><div class="kpi-sub">Cramér's V: ${((s.chi_square_category_vs_urgency || {}).cramers_v ?? 0).toFixed(4)}</div></div>
  `;

  const cats = d.category || [];
  renderChart("chart-category", "bar", cats.map((x) => x.category), cats.map((x) => x.count), "#4f46e5");

  const urgs = d.urgency || [];
  const urgPalette = { critical: "#dc2626", high: "#ea580c", medium: "#eab308", low: "#16a34a" };
  renderChart("chart-urgency", "doughnut", urgs.map((x) => x.urgency.toUpperCase()), urgs.map((x) => x.count), urgs.map((x) => urgPalette[x.urgency] || "#4f46e5"));

  const byCatSent = sent.by_category || {};
  const sentLabels = Object.keys(byCatSent);
  const sentVals = sentLabels.map((k) => byCatSent[k]);
  renderChart("chart-sentiment", "bar", sentLabels, sentVals, sentVals.map((v) => (v < 0 ? "#ef4444" : "#16a34a")), true);

  const sts = d.status || [];
  renderChart("chart-status", "bar", sts.map((x) => x.status), sts.map((x) => x.count), "#2563eb");

  const renderChi = (obj) => `
    <div class="entity-grid" style="margin-top:0;">
      <div class="entity-item"><div class="entity-label">χ² Statistic</div><div class="entity-val">${(obj.chi2_statistic ?? 0).toFixed(4)}</div></div>
      <div class="entity-item"><div class="entity-label">p-value</div><div class="entity-val">${(obj.p_value ?? 1).toFixed(6)}</div></div>
      <div class="entity-item"><div class="entity-label">Degrees of Freedom</div><div class="entity-val">${obj.degrees_of_freedom ?? 0}</div></div>
      <div class="entity-item"><div class="entity-label">Cramér's V / Significant</div><div class="entity-val">${(obj.cramers_v ?? 0).toFixed(4)} · ${obj.is_significant ? "Yes" : "No"}</div></div>
    </div>`;

  document.getElementById("scipy-cat-urg").innerHTML = renderChi(s.chi_square_category_vs_urgency || {});
  document.getElementById("scipy-cat-stat").innerHTML = renderChi(s.chi_square_category_vs_status || {});

  const out = s.outliers || {};
  const fmtIds = (ids) => (ids || []).slice(0, 8).map((id) => `<span class="chat-ticket-link" onclick="jumpToTicket(${id})">#${id}</span>`).join(" ");
  document.getElementById("outlier-cards").innerHTML = `
    <div class="kpi-card"><div class="kpi-label">Sentiment Outliers</div><div class="kpi-val">${out.sentiment_outliers?.count ?? 0}</div><div class="kpi-sub">${fmtIds(out.sentiment_outliers?.ticket_ids) || "None"}</div></div>
    <div class="kpi-card"><div class="kpi-label">Priority Outliers</div><div class="kpi-val">${out.priority_outliers?.count ?? 0}</div><div class="kpi-sub">${fmtIds(out.priority_outliers?.ticket_ids) || "None"}</div></div>
    <div class="kpi-card"><div class="kpi-label">Text Length Outliers</div><div class="kpi-val">${out.length_outliers?.count ?? 0}</div><div class="kpi-sub">${fmtIds(out.length_outliers?.ticket_ids) || "None"}</div></div>
  `;
}

/* ---------------- Agents & Workload ---------------- */

async function loadAgentsView() {
  const res = await fetch("/api/agents");
  const data = await res.json();
  const agents = data.agents || [];

  renderChart("chart-agents", "bar", agents.map((a) => a.name), agents.map((a) => a.active_tickets || 0), "#4f46e5");

  document.getElementById("agents-tbody").innerHTML = agents.map((a) => `
    <tr>
      <td><strong>${esc(a.name)}</strong><div style="font-size:11.5px;color:var(--muted);">${esc(a.email)}</div></td>
      <td><span class="badge">${esc(a.department || "General")}</span></td>
      <td><strong style="color:var(--accent);">${a.active_tickets || 0}</strong></td>
      <td>${a.resolved_tickets || 0}</td>
      <td>${a.total_tickets || 0}</td>
      <td>${Number(a.avg_active_priority || 0).toFixed(2)}</td>
      <td><button class="btn btn-ghost btn-sm" onclick="filterByAgent(${a.agent_id})">View Queue</button></td>
    </tr>
  `).join("");
}

function filterByAgent(agentId) {
  state.agentFilter = agentId;
  document.getElementById("filter-status").value = "active";
  switchView("inbox", document.querySelector('.nav-item[data-view="inbox"]'));
  loadTickets();
}

/* ---------------- Keyboard Shortcuts ---------------- */

document.addEventListener("keydown", (e) => {
  const tag = (e.target.tagName || "").toLowerCase();
  if (tag === "input" || tag === "textarea" || tag === "select") {
    if (e.key === "Escape") e.target.blur();
    return;
  }
  if (e.key === "/") {
    e.preventDefault();
    document.getElementById("global-search").focus();
  } else if (e.key === "c") {
    e.preventDefault();
    openNewTicketModal();
  } else if (e.key === "a") {
    e.preventDefault();
    toggleCopilot();
  } else if (e.key === "j" || e.key === "k") {
    if (!state.tickets.length) return;
    const idx = state.tickets.findIndex((t) => t.ticket_id === state.selectedTicketId);
    const nextIdx = e.key === "j" ? Math.min(state.tickets.length - 1, idx + 1) : Math.max(0, idx - 1);
    selectTicket(state.tickets[nextIdx].ticket_id);
  }
});

async function refreshWorkspace() {
  state.agentFilter = null;
  await Promise.all([loadHealth(), loadTickets()]);
  if (state.currentView === "analytics") loadAnalytics();
  if (state.currentView === "agents") loadAgentsView();
  showToast("Workspace synced");
}

refreshWorkspace();
