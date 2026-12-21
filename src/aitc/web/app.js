"use strict";
const TARGETS = ["category", "priority", "group"];
const $ = (id) => document.getElementById(id);
let taxonomy = {};
let prediction = null;  // the answer the model gave for the text currently in the form

async function api(path, options) {
  const response = await fetch("/api/v1" + path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error((body.error && body.error.message) || response.statusText);
  return body;
}
function say(message, isError) {
  const el = $("message");
  el.textContent = message;
  el.className = isError ? "error" : "ok";
}
const tenantPath = () => "/tenants/" + encodeURIComponent($("tenant").value);

function option(select, value, label) {
  const o = document.createElement("option");
  o.value = value; o.textContent = label;
  select.appendChild(o);
}
function resetResults() {
  prediction = null;
  $("results").hidden = true;
  $("targets").replaceChildren();
}

async function loadTenants() {
  const { tenants } = await api("/tenants");
  if (!tenants.length) { say("No tenants with trained models were found.", true); return; }
  tenants.forEach((t) => option($("tenant"), t, t));
  await loadTenant();
}
async function loadTenant() {
  resetResults();
  const info = await api(tenantPath() + "/taxonomy");
  taxonomy = info.taxonomy;
  $("banner").hidden = !info.is_synthetic;
  await loadTickets();
}

async function classify() {
  say("");
  const title = $("title").value, description = $("description").value;
  if (!title.trim() && !description.trim()) { say("Write a title or a description first.", true); return; }
  $("classify").disabled = true;
  try {
    prediction = await api(tenantPath() + "/predict", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ title, description }) });
    render(prediction);
  } catch (err) { say(err.message, true); } finally { $("classify").disabled = false; }
}

function render(result) {
  const box = $("targets"); box.replaceChildren();
  TARGETS.forEach((target) => {
    const p = result.predictions[target], labels = taxonomy[target];
    const wrap = document.createElement("div"); wrap.className = "target";
    const h = document.createElement("h3"); h.textContent = target;
    const select = document.createElement("select"); select.id = "final-" + target;
    option(select, "", labels ? "(none)" : "No model for this tenant");
    (labels || []).forEach((l) => option(select, l, l));
    select.disabled = !labels;
    select.value = p.label || "";
    wrap.append(h, select);
    if (p.label) {
      const conf = document.createElement("div"); conf.className = "conf";
      const bar = document.createElement("div"); bar.className = "bar";
      const fill = document.createElement("i"); fill.style.width = Math.round(p.confidence * 100) + "%";
      bar.appendChild(fill);
      const num = document.createElement("span"); num.textContent = Math.round(p.confidence * 100) + "% confident";
      conf.append(bar, num);
      if (p.status === "low_confidence") {
        const badge = document.createElement("span"); badge.className = "badge low"; badge.textContent = "low confidence, please check";
        conf.appendChild(badge);
      }
      wrap.appendChild(conf);
      const alt = document.createElement("div"); alt.className = "alt";
      alt.textContent = "Other likely: " + (p.top_k.slice(1).map((a) => `${a.label} ${Math.round(a.score * 100)}%`).join(", ") || "none");
      wrap.appendChild(alt);
    } else {
      const none = document.createElement("div"); none.className = "alt"; none.textContent = "No suggestion: this tenant has no passing model for " + target + ".";
      wrap.appendChild(none);
    }
    box.appendChild(wrap);
  });
  $("results").hidden = false;
}

async function submitTicket() {
  if (!prediction) return;
  $("submit").disabled = true;
  const final = {}, snapshot = {}, confidences = {}, versions = {};
  TARGETS.forEach((t) => {
    const p = prediction.predictions[t];
    final[t] = $("final-" + t).value || null;
    snapshot[t] = p.label; confidences[t] = p.confidence; versions[t] = p.model_version;
  });
  try {
    const saved = await api(tenantPath() + "/tickets", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: $("title").value, description: $("description").value, ...final,
        predictions_snapshot: snapshot, confidences, model_versions: versions }) });
    const changed = TARGETS.filter((t) => saved.was_corrected[t]);
    say(`Ticket #${saved.id} created.` + (changed.length ? ` You corrected: ${changed.join(", ")}.` : " You kept every suggestion."), false);
    $("title").value = ""; $("description").value = "";
    resetResults();
    await loadTickets();
  } catch (err) { say(err.message, true); } finally { $("submit").disabled = false; }
}

async function loadTickets() {
  const { tickets } = await api(tenantPath() + "/tickets");
  const table = $("tickets"); table.replaceChildren();
  const head = table.createTHead().insertRow();
  ["#", "Title", "Category", "Priority", "Group", "Corrected"].forEach((h) => { const th = document.createElement("th"); th.textContent = h; head.appendChild(th); });
  const body = table.createTBody();
  if (!tickets.length) { const td = body.insertRow().insertCell(); td.colSpan = 6; td.className = "muted"; td.textContent = "No tickets yet."; return; }
  tickets.forEach((t) => {
    const row = body.insertRow();
    [t.id, t.title, t.category || "–", t.priority || "–", t.group || "–", TARGETS.filter((k) => t.was_corrected[k]).join(", ") || "no"]
      .forEach((v, i) => { const td = row.insertCell(); td.textContent = v; if (i === 1) td.className = "title"; });
  });
}

$("classify").addEventListener("click", classify);
$("submit").addEventListener("click", submitTicket);
$("tenant").addEventListener("change", () => loadTenant().catch((e) => say(e.message, true)));
["title", "description"].forEach((id) => $(id).addEventListener("input", resetResults));  // old suggestions no longer match the text
loadTenants().catch((e) => say(e.message, true));
