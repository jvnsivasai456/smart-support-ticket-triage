/* Smart Triage Helpdesk SPA Controller */

const VIEW_META = {
  overview: {
    title: "Dashboard Overview",
    subtitle: "Support volume, SLA alerts, and routing status at a glance",
  },
  inbox: {
    title: "Ticket Queue",
    subtitle: "Inspect customer messages, AI analysis, and dispatch updates",
  },
  analytics: {
    title: "Analytics & Reports",
    subtitle: "Volume trends, customer sentiment polarity, and statistical insights",
  },
  agents: {
    title: "Team Workload",
    subtitle: "Agent capacity, open queue distribution, and ticket assignments",
  },
};

const state = {
  tickets: [],
  agents: [],
  lastAgentsSummary: [],
  selectedTicketId: null,
  selectedIds: new Set(),
  urgencyFilter: "All",
  overviewUrgency: "All",
  agentFilter: null,
  agentFilterName: "",
  currentView: "overview",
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

function initials(name) {
  return String(name || "?")
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((part) => part[0].toUpperCase())
    .join("");
}

function formatStatus(st) {
  const map = {
    open: "Open",
    in_progress: "In Progress",
    resolved: "Resolved",
    closed: "Closed",
  };
  return map[st] || String(st || "Open");
}

function sentimentMeta(score) {
  const s = Number(score ?? 0);
  if (s <= -0.05) return { label: "Negative", cls: "neg", val: s };
  if (s >= 0.05) return { label: "Positive", cls: "pos", val: s };
  return { label: "Neutral", cls: "neu", val: s };
}

function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  setTimeout(() => el.classList.remove("show"), 2600);
}

/* ---------------- Sidebar Collapse & Mobile Drawer ---------------- */

function toggleDesktopSidebar() {
  const sidebar = document.getElementById("app-sidebar");
  sidebar.classList.toggle("collapsed");
  setTimeout(() => {
    Object.values(state.charts).forEach((chart) => {
      if (chart && typeof chart.resize === "function") chart.resize();
    });
  }, 230);
}

function toggleMobileSidebar(forceOpen = null) {
  const sidebar = document.getElementById("app-sidebar");
  const backdrop = document.getElementById("sidebar-backdrop");
  const open = forceOpen !== null ? forceOpen : !sidebar.classList.contains("open");
  sidebar.classList.toggle("open", open);
  backdrop.classList.toggle("open", open);
}

/* ---------------- Navigation & Views ---------------- */

function switchView(viewName) {
  if (!VIEW_META[viewName]) viewName = "overview";
  state.currentView = viewName;
  toggleMobileSidebar(false);

  document.querySelectorAll(".view-panel").forEach((v) => v.classList.remove("active"));
  document.getElementById("view-" + viewName).classList.add("active");

  document.querySelectorAll(".nav-item[data-view]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewName);
  });

  document.getElementById("page-title").textContent = VIEW_META[viewName].title;
  document.getElementById("page-subtitle").textContent = VIEW_META[viewName].subtitle;

  if (viewName === "overview") loadOverviewData();
  if (viewName === "inbox") loadTickets();
  if (viewName === "analytics") loadAnalytics();
  if (viewName === "agents") loadAgentsView();
}

function applyQuickQueue(urgency, status) {
  state.urgencyFilter = urgency;
  state.agentFilter = null;
  state.agentFilterName = "";
  document.getElementById("filter-status").value = status;
  syncFilterChipsAndReset();
  switchView("inbox");
}

/* ---------------- System Health & Overview ---------------- */

async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    const d = await res.json();
    const total = Number(d.total_tickets ?? 0);
    const open = Number(d.open_queue ?? 0);
    const inProg = Number(d.in_progress ?? 0);
    const active = open + inProg;
    const resolved = Number(d.resolved_tickets ?? 0);
    const agents = Number(d.active_agents ?? 0);
    const resRate = total > 0 ? ((resolved / total) * 100).toFixed(1) : "0.0";
    const avgLoad = agents > 0 ? Math.round(active / agents) : 0;

    document.getElementById("h-total").textContent = total.toLocaleString();
    document.getElementById("h-ocr").textContent = d.ocr_available ? "Ready" : "Standby";
    document.getElementById("nav-active-count").textContent = active.toLocaleString();
    document.getElementById("nav-agent-count").textContent = agents.toLocaleString();

    document.getElementById("ov-active").textContent = active.toLocaleString();
    document.getElementById("ov-active-sub").textContent = `${open.toLocaleString()} open · ${inProg.toLocaleString()} in progress`;
    document.getElementById("ov-critical").textContent = Number(d.critical_open ?? 0).toLocaleString();
    document.getElementById("ov-res-rate").textContent = `${resRate}%`;
    document.getElementById("ov-res-sub").textContent = `${resolved.toLocaleString()} of ${total.toLocaleString()} resolved`;
    document.getElementById("ov-agents").textContent = agents.toLocaleString();
    document.getElementById("ov-agents-sub").textContent = `~${avgLoad} active tickets per agent`;
  } catch (err) {
    console.error("Health error:", err);
  }
}

async function loadOverviewData() {
  await Promise.all([
    loadOverviewQueue(state.overviewUrgency),
    loadOverviewChartsAndTeam(),
  ]);
}

async function loadOverviewQueue(urgency = "All", btnEl = null) {
  state.overviewUrgency = urgency;
  if (btnEl) {
    document.querySelectorAll("#ov-queue-tabs .seg-btn").forEach((b) => b.classList.remove("active"));
    btnEl.classList.add("active");
  }

  const params = new URLSearchParams({
    status: "active",
    urgency,
    limit: "8",
  });
  const res = await fetch("/api/tickets?" + params.toString());
  const data = await res.json();
  const rows = data.tickets || [];

  const tbody = document.getElementById("ov-queue-tbody");
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="5" class="empty-cell">No active tickets match this urgency filter.</td></tr>`;
    return;
  }

  tbody.innerHTML = rows.map((t) => {
    const sent = sentimentMeta(t.sentiment_score);
    return `
      <tr class="clickable-row" onclick="jumpToTicket(${t.ticket_id})">
        <td>
          <span class="ticket-cell-title">#${t.ticket_id} · ${esc(t.subject)}</span>
          <div class="ticket-cell-sub">${esc(t.category_name || "General")}${t.order_id ? ` · Order ${esc(t.order_id)}` : ""}</div>
        </td>
        <td><span class="badge b-${esc(t.urgency)}">${esc(t.urgency)}</span></td>
        <td>
          <span class="sentiment-pill"><span class="sent-dot ${sent.cls}"></span>${sent.label}</span>
        </td>
        <td style="white-space:nowrap;">${esc(t.agent_name || "Unassigned")}</td>
        <td><span class="badge b-status-${esc(t.status)}">${esc(formatStatus(t.status))}</span></td>
      </tr>
    `;
  }).join("");
}

async function loadOverviewChartsAndTeam() {
  try {
    const [anRes, agRes] = await Promise.all([fetch("/api/analytics"), fetch("/api/agents")]);
    const anData = await anRes.json();
    const agData = await agRes.json();

    const cats = (anData.distributions && anData.distributions.category) || [];
    renderChart(
      "chart-ov-category",
      "bar",
      cats.map((x) => x.category),
      cats.map((x) => x.count),
      "#162654",
      true,
      (label) => drillDownFilter({ category: label })
    );

    const agents = agData.agents || [];
    state.agents = agents;
    const maxActive = Math.max(1, ...agents.map((a) => Number(a.active_tickets || 0)));

    const barsEl = document.getElementById("ov-team-bars");
    if (!agents.length) {
      barsEl.innerHTML = `<div class="empty-cell">No active agents found.</div>`;
      return;
    }

    barsEl.innerHTML = agents.map((a) => {
      const active = Number(a.active_tickets || 0);
      const pct = Math.round((active / maxActive) * 100);
      return `
        <div class="team-bar-row" onclick="filterByAgent(${a.agent_id}, '${esc(a.name)}')">
          <div class="team-bar-top">
            <span><span class="team-bar-name">${esc(a.name)}</span> <span class="team-bar-dept">· ${esc(a.department || "General")}</span></span>
            <span class="team-bar-count">${active} open</span>
          </div>
          <div class="team-bar-track">
            <div class="team-bar-fill" style="width:${pct}%"></div>
          </div>
        </div>
      `;
    }).join("");
  } catch (err) {
    console.error("Overview charts error:", err);
  }
}

/* ---------------- Ticket Queue & Inspector ---------------- */

function syncFilterChipsAndReset() {
  document.querySelectorAll("#urgency-chips .chip").forEach((c) => {
    const label = c.textContent.trim().toLowerCase();
    c.classList.toggle("active", state.urgencyFilter === "All" ? label === "all" : label === state.urgencyFilter);
  });

  const agentPill = document.getElementById("agent-filter-pill");
  if (state.agentFilter) {
    agentPill.style.display = "inline-flex";
    document.getElementById("agent-filter-label").textContent = `Agent: ${state.agentFilterName || "#" + state.agentFilter}`;
  } else {
    agentPill.style.display = "none";
  }

  const cat = document.getElementById("filter-category").value;
  const st = document.getElementById("filter-status").value;
  const sort = document.getElementById("filter-sort").value;
  const search = document.getElementById("global-search").value.trim();
  const hasFilters = state.urgencyFilter !== "All" || cat !== "All" || st !== "active" || sort !== "priority" || Boolean(search) || Boolean(state.agentFilter);
  document.getElementById("reset-filters-btn").style.display = hasFilters ? "inline-flex" : "none";
}

function drillDownFilter({ category = null, urgency = null, status = null }) {
  if (category) document.getElementById("filter-category").value = category;
  if (urgency) state.urgencyFilter = urgency;
  if (status) document.getElementById("filter-status").value = status;
  state.agentFilter = null;
  state.agentFilterName = "";
  switchView("inbox");
}

function setUrgencyFilter(urg, btn) {
  state.urgencyFilter = urg;
  document.querySelectorAll("#urgency-chips .chip").forEach((c) => c.classList.remove("active"));
  btn.classList.add("active");
  loadTickets();
}

function clearAgentFilter() {
  state.agentFilter = null;
  state.agentFilterName = "";
  loadTickets();
}

function resetAllFilters() {
  state.urgencyFilter = "All";
  state.agentFilter = null;
  state.agentFilterName = "";
  document.getElementById("filter-category").value = "All";
  document.getElementById("filter-status").value = "active";
  document.getElementById("filter-sort").value = "priority";
  document.getElementById("global-search").value = "";
  loadTickets();
}

function debouncedSearch() {
  clearTimeout(state.searchTimer);
  state.searchTimer = setTimeout(() => {
    if (state.currentView !== "inbox") {
      switchView("inbox");
      return;
    }
    loadTickets();
  }, 220);
}

async function loadTickets(selectId = null) {
  syncFilterChipsAndReset();

  const cat = document.getElementById("filter-category").value;
  const st = document.getElementById("filter-status").value;
  const sort = document.getElementById("filter-sort").value;
  const search = document.getElementById("global-search").value.trim();

  const params = new URLSearchParams({
    category: cat,
    urgency: state.urgencyFilter,
    status: st,
    sort,
    limit: "80",
  });
  if (search) params.set("search", search);
  if (state.agentFilter) params.set("agent_id", String(state.agentFilter));

  const res = await fetch("/api/tickets?" + params.toString());
  const data = await res.json();

  state.tickets = data.tickets || [];
  state.agents = data.agents || [];
  state.selectedIds.clear();

  const catSelect = document.getElementById("filter-category");
  if (catSelect.options.length === 1 && data.categories) {
    data.categories.forEach((c) => {
      const opt = document.createElement("option");
      opt.value = c;
      opt.textContent = c;
      catSelect.appendChild(opt);
    });
  }

  const bulkAgentSel = document.getElementById("bulk-agent-select");
  if (bulkAgentSel && bulkAgentSel.options.length === 1 && state.agents.length) {
    state.agents.forEach((a) => {
      const opt = document.createElement("option");
      opt.value = String(a.agent_id);
      opt.textContent = a.name;
      bulkAgentSel.appendChild(opt);
    });
  }

  const totalMatches = Number(data.metrics?.total_matches ?? state.tickets.length);
  document.getElementById("feed-count").textContent =
    totalMatches > state.tickets.length
      ? `Showing top ${state.tickets.length} of ${totalMatches.toLocaleString()} matching tickets`
      : `${totalMatches.toLocaleString()} matching ticket${totalMatches === 1 ? "" : "s"}`;

  renderFeed();

  const targetId = selectId || state.selectedTicketId || (state.tickets[0] && state.tickets[0].ticket_id);
  if (targetId && state.tickets.some((t) => t.ticket_id === targetId)) {
    selectTicket(targetId);
  } else if (state.tickets.length > 0) {
    selectTicket(state.tickets[0].ticket_id);
  } else {
    document.getElementById("inspector-pane").innerHTML = `
      <div class="inspector-empty">
        <h3>No Tickets Found</h3>
        <p>Try clearing filters or broadening your search terms.</p>
      </div>`;
  }
}

function renderFeed() {
  const feedEl = document.getElementById("feed-list");
  if (!state.tickets.length) {
    feedEl.innerHTML = `<div class="empty-cell">No tickets match the selected filters.</div>`;
    syncBulkBar();
    return;
  }

  feedEl.innerHTML = state.tickets.map((t) => {
    const selected = t.ticket_id === state.selectedTicketId ? "selected" : "";
    const checked = state.selectedIds.has(t.ticket_id) ? "checked" : "";
    const dupBadge = t.duplicate_of ? `<span class="badge b-dup">Duplicate #${t.duplicate_of}</span>` : "";
    return `
      <div class="feed-item urg-${esc(t.urgency)} ${selected}" data-id="${t.ticket_id}" onclick="selectTicket(${t.ticket_id})">
        <input type="checkbox" class="feed-check" ${checked} aria-label="Select ticket #${t.ticket_id}" onclick="event.stopPropagation(); toggleSelectTicket(${t.ticket_id}, this.checked)" />
        <div class="feed-item-main">
          <div class="feed-item-top">
            <span>#${t.ticket_id} · ${esc(t.category_name || "General")}</span>
            <span>${esc(t.agent_name || "Unassigned")}</span>
          </div>
          <div class="feed-item-title">${esc(t.subject)}</div>
          <div class="feed-item-badges">
            <span class="badge b-${esc(t.urgency)}">${esc(t.urgency)}</span>
            <span class="badge b-status-${esc(t.status)}">${esc(formatStatus(t.status))}</span>
            ${dupBadge}
          </div>
        </div>
      </div>
    `;
  }).join("");
  syncBulkBar();
}

function toggleSelectTicket(ticketId, isChecked) {
  if (isChecked) state.selectedIds.add(ticketId);
  else state.selectedIds.delete(ticketId);
  syncBulkBar();
}

function toggleSelectAllVisible(isChecked) {
  state.selectedIds.clear();
  if (isChecked) {
    state.tickets.forEach((t) => state.selectedIds.add(t.ticket_id));
  }
  document.querySelectorAll(".feed-check").forEach((cb) => {
    cb.checked = isChecked;
  });
  syncBulkBar();
}

function clearBulkSelection() {
  toggleSelectAllVisible(false);
}

function syncBulkBar() {
  const count = state.selectedIds.size;
  const label = document.getElementById("bulk-count-label");
  const actions = document.getElementById("bulk-actions");
  const allBox = document.getElementById("select-all-visible");
  if (!label || !actions || !allBox) return;

  label.textContent = count > 0 ? `${count} selected` : "Select";
  actions.style.display = count > 0 ? "flex" : "none";
  allBox.checked = count > 0 && count === state.tickets.length;
}

async function runBulkUpdate(payload, successMsg) {
  const ticket_ids = Array.from(state.selectedIds);
  if (!ticket_ids.length) return;
  const res = await fetch("/api/tickets/bulk", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ticket_ids, ...payload }),
  });
  if (res.ok) {
    const out = await res.json();
    showToast(`${out.updated_count} ticket(s) ${successMsg}`);
    clearBulkSelection();
    await Promise.all([loadHealth(), loadTickets(state.selectedTicketId)]);
  } else {
    showToast("Bulk update failed");
  }
}

async function bulkResolveSelected() {
  await runBulkUpdate({ status: "resolved" }, "marked resolved");
}

async function bulkAssignAgent(agentVal) {
  if (!agentVal) return;
  await runBulkUpdate({ assigned_agent: Number(agentVal) }, "reassigned");
  document.getElementById("bulk-agent-select").value = "";
}

/* ---------------- CSV Exports ---------------- */

function csvEscape(val) {
  const s = String(val ?? "");
  return `"${s.replace(/"/g, '""')}"`;
}

function downloadCsv(filename, headers, rows) {
  const lines = [headers.map(csvEscape).join(","), ...rows.map((r) => r.map(csvEscape).join(","))];
  const blob = new Blob([lines.join("\r\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

function exportTicketsCsv() {
  if (!state.tickets.length) {
    showToast("No tickets to export");
    return;
  }
  const headers = ["Ticket ID", "Subject", "Category", "Urgency", "Status", "Priority Score", "Sentiment Score", "Assignee", "Order ID", "Customer Email", "Created At"];
  const rows = state.tickets.map((t) => [
    t.ticket_id, t.subject, t.category_name || "", t.urgency, t.status,
    t.priority_score, t.sentiment_score, t.agent_name || "Unassigned",
    t.order_id || "", t.customer_email || "", t.created_at || "",
  ]);
  downloadCsv("smart_triage_tickets.csv", headers, rows);
  showToast(`Exported ${rows.length} tickets to CSV`);
}

function exportAgentsCsv() {
  const agents = state.lastAgentsSummary || [];
  if (!agents.length) {
    showToast("No team records to export");
    return;
  }
  const headers = ["Agent ID", "Name", "Email", "Department", "Active Queue", "Resolved", "Total Assigned", "Avg Active Priority"];
  const rows = agents.map((a) => [
    a.agent_id, a.name, a.email, a.department || "General",
    a.active_tickets || 0, a.resolved_tickets || 0, a.total_tickets || 0,
    Number(a.avg_active_priority || 0).toFixed(2),
  ]);
  downloadCsv("smart_triage_team_workload.csv", headers, rows);
  showToast(`Exported ${rows.length} agents to CSV`);
}

async function selectTicket(ticketId) {
  state.selectedTicketId = ticketId;
  document.querySelectorAll(".feed-item").forEach((el) => {
    el.classList.toggle("selected", Number(el.dataset.id) === ticketId);
  });

  const pane = document.getElementById("inspector-pane");
  const res = await fetch("/api/tickets/" + ticketId);
  if (!res.ok) {
    pane.innerHTML = `<div class="card">Could not load ticket #${ticketId}.</div>`;
    return;
  }
  const t = await res.json();

  const sent = sentimentMeta(t.sentiment_score);
  const sentPct = Math.max(2, Math.min(98, ((sent.val + 1) / 2) * 100));
  const ent = t.entities || {};

  const dupBanner = t.duplicate_of
    ? `<div class="card" style="border-color:var(--gold);background:var(--gold-bg);padding:12px 16px;">
         <strong>Duplicate Ticket:</strong> Linked to primary Ticket
         <span class="chat-ticket-link" onclick="jumpToTicket(${t.duplicate_of})">#${t.duplicate_of}</span>
       </div>`
    : "";

  const childDups = (t.child_duplicates || []).length
    ? `<div class="card">
         <div class="panel-heading">Related &amp; Duplicate Tickets (${t.child_duplicates.length})</div>
         <div style="display:flex;gap:8px;flex-wrap:wrap;">
           ${t.child_duplicates
             .map((d) => `<button type="button" class="chip" onclick="jumpToTicket(${d.ticket_id})">#${d.ticket_id}</button>`)
             .join("")}
         </div>
       </div>`
    : "";

  const agentOptions = [
    `<option value="0">Unassigned</option>`,
    ...state.agents.map(
      (a) => `<option value="${a.agent_id}" ${a.agent_id === t.assigned_agent ? "selected" : ""}>${esc(a.name)} (${esc(a.department || "General")})</option>`
    ),
  ].join("");

  pane.innerHTML = `
    <div class="inspector-header">
      <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
        <span class="badge b-${esc(t.urgency)}">${esc(t.urgency)} Priority</span>
        <span class="badge b-status-${esc(t.status)}">${esc(formatStatus(t.status))}</span>
        <span class="badge">${esc(t.category_name || "General")}</span>
        <span class="badge">Score ${Number(t.priority_score ?? 0).toFixed(1)}</span>
      </div>
      <h2 class="inspector-title">#${t.ticket_id} — ${esc(t.subject)}</h2>
      <div class="inspector-meta">
        <span>Customer: <strong>${esc(t.customer_email || "Not provided")}</strong></span>
        <span>Order ID: <strong>${esc(t.order_id || "None")}</strong></span>
        <span>Created: <strong>${esc(t.created_at)}</strong></span>
      </div>
    </div>

    ${dupBanner}

    <div class="inspector-layout">
      <div class="inspector-col">
        <div class="card">
          <div class="panel-heading">Customer Message</div>
          <div class="message-box">${esc(t.body)}</div>
        </div>

        ${childDups}

        <div class="card">
          <div class="panel-heading">AI Triage Summary &amp; Extracted Details</div>
          <div>
            <div style="display:flex;justify-content:space-between;align-items:center;font-size:12.5px;">
              <span>Customer Tone</span>
              <span class="sentiment-pill">
                <span class="sent-dot ${sent.cls}"></span>
                <strong>${sent.label}</strong> (${sent.val >= 0 ? "+" : ""}${sent.val.toFixed(2)})
              </span>
            </div>
            <div class="sentiment-track"><div class="sentiment-pin" style="left:${sentPct}%;"></div></div>
          </div>

          <div class="entity-grid">
            <div class="entity-item">
              <div class="entity-label">Order References</div>
              <div class="entity-val">${esc((ent.order_ids || []).join(", ") || t.order_id || "None")}</div>
            </div>
            <div class="entity-item">
              <div class="entity-label">Email Addresses</div>
              <div class="entity-val">${esc((ent.emails || []).join(", ") || t.customer_email || "None")}</div>
            </div>
            <div class="entity-item">
              <div class="entity-label">Amounts Mentioned</div>
              <div class="entity-val">${esc((ent.amounts || []).join(", ") || "None")}</div>
            </div>
            <div class="entity-item">
              <div class="entity-label">Dates Mentioned</div>
              <div class="entity-val">${esc((ent.dates || []).join(", ") || "None")}</div>
            </div>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="panel-heading">Manage Ticket</div>

        <label class="field-label">Status</label>
        <div class="status-btn-row" id="ins-status-row">
          ${["open", "in_progress", "resolved", "closed"].map((st) => `
            <button type="button" class="status-opt ${t.status === st ? "active" : ""}" onclick="pickInspectorStatus('${st}', this)">
              ${esc(formatStatus(st))}
            </button>
          `).join("")}
        </div>

        <label class="field-label" for="ins-urgency">Urgency Level</label>
        <select id="ins-urgency" style="margin-bottom:12px;">
          ${["critical", "high", "medium", "low"].map((u) => `<option value="${u}" ${t.urgency === u ? "selected" : ""}>${u.toUpperCase()}</option>`).join("")}
        </select>

        <label class="field-label" for="ins-agent">Assigned Agent</label>
        <select id="ins-agent" style="margin-bottom:12px;">${agentOptions}</select>

        <label class="field-label" for="ins-res-note">Resolution / Handoff Note</label>
        <textarea id="ins-res-note" rows="3" placeholder="Add resolution details or notes for the team…">${esc(t.resolution_note || "")}</textarea>

        <div style="display:flex;gap:8px;margin-top:14px;">
          <button type="button" class="btn btn-primary" style="flex:1;" onclick="saveTicketChanges(${t.ticket_id})">Save Changes</button>
          ${t.status !== "resolved" ? `<button type="button" class="btn btn-forest" onclick="quickResolveTicket(${t.ticket_id})">Resolve</button>` : ""}
        </div>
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
    showToast(`Ticket #${ticketId} saved`);
    await Promise.all([loadHealth(), loadTickets(ticketId)]);
  } else {
    showToast(`Could not update ticket #${ticketId}`);
  }
}

async function quickResolveTicket(ticketId) {
  document.getElementById("inspector-pane").dataset.pendingStatus = "resolved";
  await saveTicketChanges(ticketId);
}

async function jumpToTicket(ticketId) {
  document.getElementById("filter-status").value = "All";
  state.urgencyFilter = "All";
  state.agentFilter = null;
  state.agentFilterName = "";
  state.selectedTicketId = ticketId;
  switchView("inbox");
  await loadTickets(ticketId);
  selectTicket(ticketId);
}

/* ---------------- New Ticket Modal ---------------- */

function openNewTicketModal() {
  document.getElementById("new-ticket-modal").classList.add("open");
  document.getElementById("nt-subject").focus();
}

function closeNewTicketModal() {
  document.getElementById("new-ticket-modal").classList.remove("open");
}

function updateFileLabel(input) {
  const lbl = document.getElementById("nt-drop-label");
  lbl.textContent = input.files.length ? `Attached: ${input.files[0].name}` : "Click to attach a PNG or JPG screenshot";
}

async function submitNewTicket(e) {
  e.preventDefault();
  const btn = document.getElementById("nt-submit-btn");
  btn.disabled = true;
  btn.textContent = "Creating & Triaging…";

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

    showToast(`Ticket #${result.ticket_id} created (${result.category} · ${result.urgency.toUpperCase()})`);
    await Promise.all([loadHealth(), jumpToTicket(result.ticket_id)]);
  } catch (err) {
    showToast("Error: " + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Create & Triage";
  }
}

/* ---------------- Slide-Out AI Assistant ---------------- */

function toggleCopilot(forceState = null) {
  const drawer = document.getElementById("copilot-drawer");
  const open = forceState !== null ? forceState : !drawer.classList.contains("open");
  drawer.classList.toggle("open", open);
  if (open) document.getElementById("copilot-input").focus();
}

function formatBotMessage(text) {
  return esc(text)
    .replace(/^###\s+(.+)$/gm, `<strong style="color:var(--navy);font-size:13.5px;">$1</strong>`)
    .replace(/\*\*(.+?)\*\*/g, `<strong>$1</strong>`)
    .replace(/\*(.+?)\*/g, `<em style="color:var(--muted);">$1</em>`)
    .replace(/`([^`]+)`/g, `<code style="background:var(--surface-2);padding:1px 5px;border-radius:4px;color:var(--navy);font-size:12px;border:1px solid var(--border);">$1</code>`)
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

/* ---------------- Analytics & Charts ---------------- */

function renderChart(canvasId, type, labels, values, colors, horizontal = false, onBarClick = null) {
  if (typeof Chart === "undefined") return;
  const el = document.getElementById(canvasId);
  if (!el) return;
  if (state.charts[canvasId]) state.charts[canvasId].destroy();
  const ctx = el.getContext("2d");
  el.style.cursor = onBarClick ? "pointer" : "default";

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
      layout: { padding: { right: 14, left: 4 } },
      onClick: (evt, elements) => {
        if (onBarClick && elements && elements.length > 0) {
          const idx = elements[0].index;
          onBarClick(labels[idx], idx);
        }
      },
      plugins: { legend: { display: type === "doughnut", position: "bottom", labels: { color: "#162654", padding: 14 } } },
      scales: type === "doughnut" ? {} : {
        x: { ticks: { color: "#667085" }, grid: { color: "rgba(22, 38, 84, 0.05)" } },
        y: { ticks: { color: "#667085" }, grid: { color: "rgba(22, 38, 84, 0.05)" } },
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
  const chiCatUrg = s.chi_square_category_vs_urgency || {};

  document.getElementById("analytics-kpis").innerHTML = `
    <div class="metric-card accent-navy">
      <div class="metric-head"><span class="metric-label">Total Tickets Analyzed</span></div>
      <div class="metric-value">${(s.total_tickets ?? 0).toLocaleString()}</div>
      <div class="metric-sub">Full historical dataset</div>
    </div>
    <div class="metric-card accent-gold">
      <div class="metric-head"><span class="metric-label">Avg Customer Sentiment</span></div>
      <div class="metric-value">${(sent.overall_mean ?? 0).toFixed(3)}</div>
      <div class="metric-sub">Median: ${(sent.overall_median ?? 0).toFixed(3)}</div>
    </div>
    <div class="metric-card accent-terra">
      <div class="metric-head"><span class="metric-label">Sentiment Spread</span></div>
      <div class="metric-value">${(sent.overall_min ?? 0).toFixed(2)} to ${(sent.overall_max ?? 0).toFixed(2)}</div>
      <div class="metric-sub">Std Dev: ${(sent.overall_std ?? 0).toFixed(3)}</div>
    </div>
    <div class="metric-card accent-forest">
      <div class="metric-head"><span class="metric-label">Category vs Urgency (p)</span></div>
      <div class="metric-value">${(chiCatUrg.p_value ?? 1).toFixed(4)}</div>
      <div class="metric-sub">${chiCatUrg.is_significant ? "Statistically significant" : "Independent distribution"}</div>
    </div>
  `;

  const cats = d.category || [];
  renderChart("chart-category", "bar", cats.map((x) => x.category), cats.map((x) => x.count), "#162654", false, (label) => drillDownFilter({ category: label }));

  const urgs = d.urgency || [];
  const urgPalette = { critical: "#a13520", high: "#d7912f", medium: "#162654", low: "#1e6f50" };
  renderChart("chart-urgency", "doughnut", urgs.map((x) => x.urgency.toUpperCase()), urgs.map((x) => x.count), urgs.map((x) => urgPalette[x.urgency] || "#162654"), false, (label) => drillDownFilter({ urgency: label.toLowerCase(), status: "All" }));

  const byCatSent = sent.by_category || {};
  const sentLabels = Object.keys(byCatSent);
  const sentVals = sentLabels.map((k) => byCatSent[k]);
  renderChart("chart-sentiment", "bar", sentLabels, sentVals, sentVals.map((v) => (v < 0 ? "#a13520" : "#1e6f50")), true, (label) => drillDownFilter({ category: label }));

  const sts = d.status || [];
  renderChart("chart-status", "bar", sts.map((x) => formatStatus(x.status)), sts.map((x) => x.count), "#d7912f", false, (_, idx) => drillDownFilter({ status: (sts[idx] && sts[idx].status) || "All" }));

  const renderChi = (obj) => `
    <div class="entity-grid" style="margin-top:0;">
      <div class="entity-item"><div class="entity-label">Chi-Square (χ²)</div><div class="entity-val">${(obj.chi2_statistic ?? 0).toFixed(4)}</div></div>
      <div class="entity-item"><div class="entity-label">p-value</div><div class="entity-val">${(obj.p_value ?? 1).toFixed(6)}</div></div>
      <div class="entity-item"><div class="entity-label">Degrees of Freedom</div><div class="entity-val">${obj.degrees_of_freedom ?? 0}</div></div>
      <div class="entity-item"><div class="entity-label">Correlation (Cramér's V)</div><div class="entity-val">${(obj.cramers_v ?? 0).toFixed(4)} (${obj.is_significant ? "Significant" : "Independent"})</div></div>
    </div>`;

  document.getElementById("scipy-cat-urg").innerHTML = renderChi(chiCatUrg);
  document.getElementById("scipy-cat-stat").innerHTML = renderChi(s.chi_square_category_vs_status || {});

  const out = s.outliers || {};
  const fmtIds = (ids) => (ids || []).slice(0, 8).map((id) => `<span class="chat-ticket-link" onclick="jumpToTicket(${id})">#${id}</span>`).join(" ");
  document.getElementById("outlier-cards").innerHTML = `
    <div class="subpanel">
      <div class="entity-label">Extreme Sentiment Outliers</div>
      <div style="font-size:22px;font-weight:800;color:var(--navy);margin:4px 0;">${out.sentiment_outliers?.count ?? 0}</div>
      <div style="font-size:12px;">${fmtIds(out.sentiment_outliers?.ticket_ids) || "None"}</div>
    </div>
    <div class="subpanel">
      <div class="entity-label">Priority Score Outliers</div>
      <div style="font-size:22px;font-weight:800;color:var(--navy);margin:4px 0;">${out.priority_outliers?.count ?? 0}</div>
      <div style="font-size:12px;">${fmtIds(out.priority_outliers?.ticket_ids) || "None"}</div>
    </div>
    <div class="subpanel">
      <div class="entity-label">Message Length Outliers</div>
      <div style="font-size:22px;font-weight:800;color:var(--navy);margin:4px 0;">${out.length_outliers?.count ?? 0}</div>
      <div style="font-size:12px;">${fmtIds(out.length_outliers?.ticket_ids) || "None"}</div>
    </div>
  `;
}

/* ---------------- Team & Agents View ---------------- */

async function loadAgentsView() {
  const res = await fetch("/api/agents");
  const data = await res.json();
  const agents = data.agents || [];
  state.agents = agents;
  state.lastAgentsSummary = agents;

  if (typeof Chart !== "undefined") {
    const el = document.getElementById("chart-agents");
    if (el) {
      if (state.charts["chart-agents"]) state.charts["chart-agents"].destroy();
      state.charts["chart-agents"] = new Chart(el.getContext("2d"), {
        type: "bar",
        data: {
          labels: agents.map((a) => a.name),
          datasets: [
            { label: "Active Queue", data: agents.map((a) => a.active_tickets || 0), backgroundColor: "#162654", borderRadius: 6 },
            { label: "Resolved", data: agents.map((a) => a.resolved_tickets || 0), backgroundColor: "#1e6f50", borderRadius: 6 },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { position: "top", labels: { color: "#162654" } } },
          scales: {
            x: { ticks: { color: "#667085" }, grid: { color: "rgba(22, 38, 84, 0.05)" } },
            y: { ticks: { color: "#667085" }, grid: { color: "rgba(22, 38, 84, 0.05)" } },
          },
        },
      });
    }
  }

  document.getElementById("agents-tbody").innerHTML = agents.map((a) => `
    <tr>
      <td>
        <div class="agent-row-cell">
          <span class="avatar-badge">${esc(initials(a.name))}</span>
          <div>
            <strong>${esc(a.name)}</strong>
            <div style="font-size:11.5px;color:var(--muted);">${esc(a.email)}</div>
          </div>
        </div>
      </td>
      <td><span class="badge">${esc(a.department || "General")}</span></td>
      <td><strong style="color:var(--navy);">${a.active_tickets || 0}</strong></td>
      <td><span style="color:var(--forest);font-weight:700;">${a.resolved_tickets || 0}</span></td>
      <td>${a.total_tickets || 0}</td>
      <td>${Number(a.avg_active_priority || 0).toFixed(2)}</td>
      <td style="text-align:right;"><button class="btn btn-ghost btn-sm" onclick="filterByAgent(${a.agent_id}, '${esc(a.name)}')">View Queue →</button></td>
    </tr>
  `).join("");
}

function filterByAgent(agentId, agentName = "") {
  state.agentFilter = agentId;
  state.agentFilterName = agentName;
  document.getElementById("filter-status").value = "active";
  switchView("inbox");
}

/* ---------------- Keyboard Navigation & Sync ---------------- */

document.addEventListener("keydown", (e) => {
  const tag = (e.target.tagName || "").toLowerCase();
  if (tag === "input" || tag === "textarea" || tag === "select") {
    if (e.key === "Escape") e.target.blur();
    return;
  }
  if (e.key === "/") {
    e.preventDefault();
    document.getElementById("global-search").focus();
  } else if (state.currentView === "inbox" && (e.key === "j" || e.key === "k")) {
    if (!state.tickets.length) return;
    const idx = state.tickets.findIndex((t) => t.ticket_id === state.selectedTicketId);
    const nextIdx = e.key === "j" ? Math.min(state.tickets.length - 1, idx + 1) : Math.max(0, idx - 1);
    selectTicket(state.tickets[nextIdx].ticket_id);
  }
});

async function refreshWorkspace() {
  await loadHealth();
  if (state.currentView === "overview") await loadOverviewData();
  if (state.currentView === "inbox") await loadTickets();
  if (state.currentView === "analytics") await loadAnalytics();
  if (state.currentView === "agents") await loadAgentsView();
  showToast("Dashboard synced");
}

window.addEventListener("resize", () => {
  Object.values(state.charts).forEach((chart) => {
    if (chart && typeof chart.resize === "function") chart.resize();
  });
});

loadHealth();
loadOverviewData();
