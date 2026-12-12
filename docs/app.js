const sidebar = document.querySelector("#sidebar");
const panel = document.querySelector("#panel");
const canvas = document.querySelector("#axis-map");
const count = new Intl.NumberFormat("en-US");
const names = {
  all: "All domains",
  gsm8k_rollout: "GSM8K rollout",
  gsm8k_self_rollout: "GSM8K rollout",
  gsm8k_reference: "GSM8K reference",
  hard_math_rollout: "Hard math rollout",
  hard_math_reference: "Hard math reference",
  instruction_sft: "Instruction",
  pretraining_text: "Pretraining text",
  code_sft: "Code",
};
const modes = {
  sgd: "Natural SGD",
  equal: "Equal-norm",
  impact: "Representation log-odds per unit",
};
const collections = {train: "Training archive", scan: "Seven-domain scan"};
const state = {axis: 4, view: "axes", signal: "activation", activation: "sgd", domain: "all",
  collection: "train", key: null, token: null, manifest: null};
const cache = new Map();
let renderVersion = 0;
let mapPoints = [];

function load(path, binary = false) {
  if (!cache.has(path)) {
    const promise = fetch(`./data/${path}`).then(response => {
      if (!response.ok) throw new Error(`Could not read ${path} (${response.status}).`);
      return binary ? response.arrayBuffer() : response.json();
    });
    cache.set(path, promise);
    promise.catch(() => cache.delete(path));
  }
  return cache.get(path);
}

function make(tag, className = "", text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function button(text, action, className = "") {
  const node = make("button", className, text);
  node.type = "button";
  node.addEventListener("click", action);
  return node;
}

function select(label, entries, value, change) {
  const wrapper = make("label", "", label);
  const field = make("select");
  for (const [key, text] of entries) {
    const option = make("option", "", text);
    option.value = key;
    field.append(option);
  }
  field.value = value;
  field.addEventListener("change", () => change(field.value));
  wrapper.append(field);
  return wrapper;
}

function segmented(label, entries, active, change) {
  const wrapper = make("div", "segmented");
  wrapper.setAttribute("role", "group");
  wrapper.setAttribute("aria-label", label);
  for (const [key, text] of entries) {
    const item = button(text, () => change(key));
    item.setAttribute("aria-pressed", key === active);
    wrapper.append(item);
  }
  return wrapper;
}

function axisId(value) {
  return String(value).padStart(3, "0");
}

function signed(value) {
  if (!value) return "0";
  const magnitude = Math.abs(value);
  return (value < 0 ? "−" : "+") + (magnitude >= 0.001 && magnitude < 100
    ? Number(magnitude.toPrecision(3)).toString()
    : magnitude.toExponential(2));
}

function visibleToken(piece) {
  return piece.trim() ? piece : piece.replaceAll(" ", "␣").replaceAll("\n", "↵")
    .replaceAll("\r", "↵").replaceAll("\t", "⇥") || "∅";
}

function highlight(piece) {
  const token = make("mark", piece.trim() ? "" : "whitespace", visibleToken(piece));
  if (!piece.trim()) token.title = piece ? "Whitespace token" : "Empty decoded token piece";
  return token;
}

function excerpt(context, position, full = false) {
  const pieces = context.pieces;
  const start = full ? 0 : Math.max(position - 17, 0);
  const end = full ? pieces.length : Math.min(position + 20, pieces.length);
  const paragraph = make("p", full ? "" : "excerpt");
  paragraph.append(
    (start > 0 ? "… " : "") + pieces.slice(start, position).join(""),
    highlight(pieces[position]),
    pieces.slice(position + 1, end).join("") + (end < pieces.length ? " …" : ""),
  );
  return paragraph;
}

function contextCard(context, position, tokenId, score, sign, inspect) {
  const card = make("article", `evidence-card ${sign}`);
  const header = make("header", "card-top");
  const problem = context.problem.split("\n")[0];
  header.append(make("span", "", problem.length > 60 ? problem.slice(0, 57) + "…" : problem),
    make("span", "score", signed(score)));
  card.append(header, excerpt(context, position));
  const actions = make("div", "card-actions");
  const full = make("details");
  const content = make("div", "full-text");
  content.append(make("span", "prompt", context.prompt), excerpt(context, position, true));
  full.append(make("summary", "", "Full context"), content);
  actions.append(full);
  if (inspect) actions.append(button("Inspect token " + tokenId, inspect, "text-button"));
  card.append(actions);
  return card;
}

function route(hash, scroll = false) {
  if (location.hash === hash) applyRoute();
  else {
    history.pushState(null, "", hash);
    applyRoute();
  }
  if (scroll) document.querySelector("#explorer").scrollIntoView({block: "start"});
}

function axisRoute(id, scroll = false) {
  route("#axes/" + axisId(id), scroll);
}

function tokenRoute(collection, id) {
  route(`#tokens/${collection}${Number.isSafeInteger(id) ? "/" + id : ""}`);
}

function applyRoute() {
  if (!state.manifest) return;
  const [view, choice, id] = location.hash.slice(1).split("/");
  if (view === "explorer" || view === "method") return;
  state.view = view === "tokens" ? "tokens" : "axes";
  if (state.view === "axes" && choice && /^\d+$/.test(choice)) {
    state.axis = Math.max(1, Math.min(state.manifest.rank, Number(choice)));
  }
  if (state.view === "tokens" && Object.hasOwn(collections, choice)) {
    state.collection = choice;
    state.token = id && /^\d+$/.test(id) ? Number(id) : null;
    state.key = null;
  }
  render();
}

function renderMap() {
  const ratio = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  canvas.width = Math.round(rect.width * ratio);
  canvas.height = Math.round(rect.height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  const w = rect.width, h = rect.height;
  ctx.clearRect(0, 0, w, h);
  const inset = 19;
  ctx.strokeStyle = "#3a5146";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 10; i++) {
    const x = inset + i * (w - inset * 2) / 10;
    ctx.beginPath(); ctx.moveTo(x, inset); ctx.lineTo(x, h - inset); ctx.stroke();
  }
  for (let i = 0; i <= 5; i++) {
    const y = inset + i * (h - inset * 2) / 5;
    ctx.beginPath(); ctx.moveTo(inset, y); ctx.lineTo(w - inset, y); ctx.stroke();
  }
  if (!state.manifest) return;
  const points = state.manifest.axes.map(a => a.position.map(v => Math.asinh(4 * v)));
  const bounds = [0, 1].map(k => [Math.min(...points.map(p => p[k])), Math.max(...points.map(p => p[k]))]);
  const energy = state.manifest.axes.map(a => a.log_rms);
  const maxEnergy = Math.max(...energy), minEnergy = Math.min(...energy);
  mapPoints = points.map(([u, v], index) => ({
    id: index + 1,
    x: 2 * inset + (u - bounds[0][0])/(bounds[0][1] - bounds[0][0]) * (w - inset * 4),
    y: 2 * inset + (bounds[1][1] - v)/(bounds[1][1] - bounds[1][0]) * (h - inset * 4),
    energy: (energy[index] - minEnergy)/(maxEnergy - minEnergy),
  }));
  for (const {x, y, energy: size} of mapPoints) {
    ctx.fillStyle = size > .7 ? "rgba(237,203,167,.72)" : "rgba(169,200,177,.64)";
    ctx.beginPath(); ctx.arc(x, y, 1.35 + size * 1.65, 0, 2 * Math.PI); ctx.fill();
  }
  const {x, y} = mapPoints[state.axis - 1];
  ctx.strokeStyle = "#f4b281"; ctx.lineWidth = 1.1;
  ctx.beginPath(); ctx.arc(x, y, 9, 0, 2 * Math.PI); ctx.stroke();
  ctx.fillStyle = "#f6ad73";
  ctx.beginPath(); ctx.arc(x, y, 4.5, 0, 2 * Math.PI); ctx.fill();
  ctx.font = "11px ui-monospace, monospace";
  ctx.fillText(axisId(state.axis), x > w - 60 ? x - 35 : x + 12, y - 7);
  document.querySelector("#map-current").textContent = "AXIS " + axisId(state.axis);
}

function mapHit(event) {
  const pt = mapPoints.reduce((best, current) => {
    const d = Math.hypot(current.x-event.offsetX, current.y-event.offsetY);
    return d < best.d ? {point: current, d} : best;
  }, {point:null, d:14});
  return pt.point;
}

canvas.addEventListener("mousemove", event => { canvas.style.cursor = mapHit(event) ? "pointer" : ""; });
canvas.addEventListener("click", event => {
  const point = mapHit(event);
  if (point) axisRoute(point.id, true);
});
new ResizeObserver(renderMap).observe(canvas);

function inputForm(label, attrs, submit) {
  const group = make("div");
  const caption = make("label", "form-label", label);
  const form = make("form", "inline-form");
  const input = make("input");
  Object.entries(attrs).forEach(([key, val]) => input.setAttribute(key, val));
  caption.htmlFor = attrs.id;
  const go = make("button", "", "Go");
  go.type = "submit";
  form.append(input, go);
  form.addEventListener("submit", event => {
    event.preventDefault();
    const message = submit(input.value);
    if (message) {
      input.setCustomValidity(message);
      input.reportValidity();
    }
  });
  input.addEventListener("input", () => input.setCustomValidity(""));
  group.append(caption, form);
  return group;
}

function axisSidebar() {
  const wrap = make("div", "side-content");
  const heading = make("div", "side-head");
  heading.append(make("span", "", "ICA axes"), make("span", "side-count", count.format(state.manifest.rank)));
  const form = inputForm("Jump to an axis", {
    id: "axis-entry", type: "number", inputmode: "numeric", min: 1, max: state.manifest.rank,
    required: "", placeholder: "1–256",
  }, value => axisRoute(Number(value)));
  const grid = make("div", "axis-grid");
  grid.setAttribute("role", "group");
  grid.setAttribute("aria-label", "Choose one of 256 axes");
  for (const {id} of state.manifest.axes) {
    const node = button(axisId(id), () => axisRoute(id));
    node.setAttribute("aria-label", "Axis " + axisId(id));
    node.setAttribute("aria-pressed", id === state.axis);
    node.tabIndex = id === state.axis ? 0 : -1;
    grid.append(node);
  }
  grid.addEventListener("keydown", event => {
    const columns = getComputedStyle(grid).gridTemplateColumns.split(" ").length;
    const moves = {ArrowLeft: -1, ArrowRight: 1, ArrowUp: -columns, ArrowDown: columns};
    if (!Object.hasOwn(moves, event.key)) return;
    event.preventDefault();
    const next = Math.max(1, Math.min(state.manifest.rank, state.axis + moves[event.key]));
    axisRoute(next);
    sidebar.querySelector("[aria-pressed=true]")?.focus({preventScroll:true});
  });
  const note = make("p", "side-note", "Choose an axis to see its strongest activations and effects.");
  wrap.append(heading, form, grid, note);
  sidebar.replaceChildren(wrap);
  const selected = grid.children[state.axis - 1];
  grid.scrollTop = Math.max(0, selected.offsetTop - grid.offsetTop - 75);
}

function signalControls() {
  const filters = make("div", "filters");
  const options = make("div", "filter-options");
  const tab = segmented("Axis evidence", [["activation","Activations"],["effect","Axis effects"]],
    state.signal, signal => { state.signal = signal; render(); });
  if (state.signal === "activation") {
    options.append(select("Update scale", [["sgd",modes.sgd],["equal",modes.equal]],
      state.activation, mode => { state.activation = mode; render(); }));
  }
  options.append(select("Text domain", ["all",...state.manifest.domains].map(d => [d,names[d] || d]),
    state.domain, domain => { state.domain = domain; render(); }));
  filters.append(tab, options);
  return filters;
}

function interpretationCard(record) {
  const card = make("section", "interpretation-card");
  const header = make("div", "interpretation-header");
  header.append(make("p", "panel-kicker", "FUNCTIONAL HYPOTHESIS"),
    make("span", "confidence", record.confidence + " confidence"));
  card.append(header,make("h4", "subheading", record.title),make("p", "", record.hypothesis),
    make("p", "metric-note interpretation-limit", record.limitation));
  const labels = {A:"Natural SGD activation",E:"Equal-norm activation",D:"Decoder effect"};
  const evidence = make("div", "interpretation-evidence");
  evidence.append(make("span", "metric-note", "Evidence tokens"));
  for (const {kind, token_id: id} of record.evidence) {
    const link = make("a", "evidence-token", kind + " " + id);
    const channel = labels[kind[0]];
    const sign = kind.endsWith("+") ? "positive" : "negative";
    link.href = "#tokens/scan/" + id;
    link.setAttribute("aria-label", channel + ", " + sign + ", token " + id);
    link.title = channel + " · " + sign;
    evidence.append(link);
  }
  card.append(evidence);
  return card;
}

async function evidence(list, coordinates, labels, inspect = false) {
  const columns = make("div", "evidence-grid");
  for (const [sign, title] of Object.entries(labels)) {
    const column = make("section", sign);
    const head = make("h4", "column-title");
    head.append(make("span", "color-key"), title);
    column.append(head);
    const cards = await Promise.all(list[sign].map(async ([row, score]) => {
      const [key, position, tokenId] = coordinates[row];
      const context = await load(`contexts/${key}.json`);
      return contextCard(context, position, tokenId, score, sign,
        inspect ? () => tokenRoute("scan", tokenId) : null);
    }));
    if (cards.length) column.append(...cards);
    else column.append(make("p", "empty", "No samples of this sign in the selected domain."));
    columns.append(column);
  }
  return columns;
}

async function renderAxis(version) {
  axisSidebar();
  const axis = state.axis;
  const isActivation = state.signal === "activation";
  const mode = isActivation ? state.activation : "impact";
  const domain = state.domain;
  const heading = make("div", "axis-heading");
  const navigation = make("div", "axis-navigation");
  const prev = button("Previous", () => axisRoute(axis - 1));
  const next = button("Next", () => axisRoute(axis + 1));
  prev.disabled = axis === 1;
  next.disabled = axis === state.manifest.rank;
  navigation.append(prev, next);
  heading.append(make("h3", "", "Axis " + axisId(axis)), navigation);
  const summary = isActivation
    ? "Which training tokens drive this axis in either direction?"
    : "Which tokens gain or lose the most representation log-odds along this axis?";
  const slot = make("div", "", undefined);
  const hypothesis = make("div");
  slot.append(make("p", "loading", "Loading token examples…"));
  panel.replaceChildren(make("p", "panel-kicker", "SIGNED ICA EVIDENCE"),heading,
    make("p", "panel-summary", summary),hypothesis,signalControls(),slot);
  const [payload, indices, interpretations] = await Promise.all([
    load(`axes/${axisId(axis)}.json`),load("scan-index.json"),load("interpretations.json"),
  ]);
  if (version !== renderVersion) return;
  if (interpretations[axisId(axis)]) hypothesis.replaceChildren(interpretationCard(interpretations[axisId(axis)]));
  const subset = payload[mode][domain];
  const line = make("div", "evidence-controls");
  line.append(make("p", "", isActivation ? `${modes[mode]} activation` : modes.impact),
    make("p", "", `${count.format(domain === "all" ? state.manifest.scan_tokens : 1000)} scored positions`));
  const cards = await evidence(subset,indices,isActivation
    ? {positive:"Top activations",negative:"Bottom activations"}
    : {positive:"Most positive effects",negative:"Most negative effects"},true);
  if (version === renderVersion) slot.replaceChildren(line,cards);
}

function locateToken(catalog, id) {
  if (!Number.isSafeInteger(id)) return null;
  for (const row of catalog) {
    const found = row.positions.findIndex(entry => entry[1] === id);
    if (found >= 0) return [row, found];
  }
  return null;
}

function tokenSidebar(catalog, selected, position) {
  const wrapper = make("div", "side-content token-controls");
  const title = make("div", "side-head");
  const total = state.collection === "train" ? state.manifest.archive_training_tokens : state.manifest.scan_tokens;
  title.append(make("span", "", "Training tokens"),make("span", "side-count", count.format(total)));
  const dataset = select("Collection",Object.entries(collections),state.collection,collection => tokenRoute(collection));
  const filterLabel = make("label", "form-label", "Find a response");
  const search = make("input");
  search.type = "search";
  search.id = "response-search";
  search.placeholder = "Search prompt text";
  filterLabel.htmlFor = search.id;
  const filter = make("div");
  filter.append(filterLabel,search);
  const choices = make("select", "response-select");
  choices.size = 7;
  choices.setAttribute("aria-label", "Available responses");
  function updateChoices() {
    const matches = catalog.filter(q => (q.title + " " + (names[q.domain] || q.domain)).toLowerCase()
      .includes(search.value.toLowerCase().trim()));
    const options = matches.map(q => {
      const label = q.rollout === null ? q.title : `R${q.rollout + 1} · ${q.title}`;
      const opt = make("option", "", label);
      opt.value = q.key;
      return opt;
    });
    choices.replaceChildren(...options);
    choices.value = selected.key;
    shown.textContent = `${count.format(matches.length)} of ${count.format(catalog.length)} responses`;
  }
  const shown = make("p", "token-count");
  search.addEventListener("input",updateChoices);
  choices.addEventListener("change", () => {
    const q = catalog.find(item => item.key === choices.value);
    if (q) tokenRoute(state.collection,q.positions[0][1]);
  });
  updateChoices();
  const jump = inputForm("Jump to token ID",{
    id:"token-entry", type:"number",inputmode:"numeric",min:0,required:"",value:position[1],
  }, value => locateToken(catalog,Number(value))
    ? void tokenRoute(state.collection,Number(value))
    : "This token ID is outside the current collection.");
  wrapper.append(title,dataset,filter,choices,shown,jump);
  sidebar.replaceChildren(wrapper);
}

function readCombination(buffer, length, index) {
  const rank = state.manifest.rank, examples = state.manifest.examples_per_sign;
  const bytes = length * (rank * 4 + examples * 2 * 8);
  if (buffer.byteLength !== bytes) throw new Error("The token shard has an unexpected size.");
  const layout = new DataView(buffer);
  const weights = Array.from({length:rank},(_,k) => layout.getFloat32((index*rank+k)*4,true));
  const ranks = (sign) => Array.from({length:examples},(_,k) => {
    const start = length * rank * 4 + ((index*2+sign)*examples+k)*8;
    return [layout.getUint32(start,true),layout.getFloat32(start+4,true)];
  });
  return {weights, positive:ranks(0).filter(p => p[1]>0), negative:ranks(1).filter(p => p[1]<0)};
}

function weightsPanel(weights) {
  const section = make("section", "weights");
  const title = make("div", "weights-head");
  title.append(make("h4", "subheading", "Axis weights"),make("span", "metric-note", "256 signed coefficients"));
  const dots = make("div", "weights-grid");
  dots.setAttribute("role", "group");
  dots.setAttribute("aria-label", "All 256 axis coefficients in axis order");
  const maximum = Math.max(...weights.map(Math.abs),1e-40);
  for (const [index, value] of weights.entries()) {
    const dot = button("", () => axisRoute(index + 1));
    const magnitude = Math.sqrt(Math.abs(value) / maximum);
    dot.style.setProperty("--cell",value === 0 ? "#e5e6db" :
      `rgba(${value > 0 ? "190,88,46" : "49,117,139"},${.15+.85*magnitude})`);
    const label = `Axis ${axisId(index+1)}, coefficient ${signed(value)}`;
    dot.title = label;
    dot.setAttribute("aria-label", label);
    dots.append(dot);
  }
  const byMagnitude = weights.map((value,index) => ({value,index})).sort((a,b) => Math.abs(b.value)-Math.abs(a.value));
  const list = make("div");
  let expanded = false;
  const toggle = button("Show all 256 weights",() => {
    expanded = !expanded;
    update();
  },"text-button");
  toggle.setAttribute("aria-expanded","false");
  function update() {
    list.replaceChildren();
    for (const {value,index} of byMagnitude.slice(0,expanded ? weights.length : 8)) {
      const row = make("div", `weight-row ${value < 0 ? "negative" : "positive"}`);
      const label = button(axisId(index+1),()=>axisRoute(index+1),"text-button");
      label.setAttribute("aria-label","Open axis "+axisId(index+1));
      const track = make("div","track");
      track.setAttribute("aria-hidden","true");
      const fill = make("i");
      const width = 50*Math.abs(value)/maximum;
      fill.style.width = `${width}%`;
      fill.style.left = `${value < 0 ? 50-width : 50}%`;
      track.append(fill);
      row.append(label,track,make("span","signed",signed(value)));
      list.append(row);
    }
    toggle.textContent = expanded ? "Show eight largest weights" : "Show all 256 weights";
    toggle.setAttribute("aria-expanded",String(expanded));
  }
  update();
  section.append(title,dots,list,toggle);
  return section;
}

function tokenPicker(context, row, selected, collection) {
  const wrap = make("section", "token-section");
  const label = make("label", "", "Select a token in this response");
  const text = make("div", "token-run");
  text.setAttribute("role","group");
  text.setAttribute("aria-label","Click a scored token to view its axis weights");
  const ids = new Map(row.positions);
  let active;
  for (const [i,piece] of context.pieces.entries()) {
    if (!ids.has(i)) {
      text.append(make("span","inactive",piece));
      continue;
    }
    const selectedHere = i === selected;
    const node = make("span","select-token",selectedHere ? visibleToken(piece) : piece || "∅");
    node.title = `Token ${ids.get(i)} ${visibleToken(piece)}`;
    node.setAttribute("role","button");
    node.tabIndex = 0;
    node.setAttribute("aria-label",node.title);
    node.setAttribute("aria-pressed",String(selectedHere));
    const open = () => tokenRoute(collection,ids.get(i));
    node.addEventListener("click",open);
    node.addEventListener("keydown",event => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        open();
        panel.querySelector(".select-token[aria-pressed=true]")?.focus();
      }
    });
    if (selectedHere) active = node;
    text.append(node);
  }
  wrap.append(label,text);
  requestAnimationFrame(() => {
    if (active && text.isConnected) text.scrollTop = Math.max(0,active.offsetTop-text.offsetTop-35);
  });
  return wrap;
}

async function renderToken(version) {
  const collection = state.collection, id = state.token;
  const catalog = await load(`${collection}-catalog.json`);
  if (version !== renderVersion) return;
  const initial = collection === "train" ? locateToken(catalog,219) : locateToken(catalog,96414);
  const [row, index] = locateToken(catalog,id) || initial || [catalog[0],0];
  const [position, tokenId] = row.positions[index];
  tokenSidebar(catalog,row,row.positions[index]);
  const [context, binary, probes] = await Promise.all([
    load(`contexts/${row.key}.json`),load(`compositions/${row.key}.bin`,true),
    load(collection === "train" ? "probe-index.json" : "scan-index.json"),
  ]);
  if (version !== renderVersion) return;
  const parts = readCombination(binary,row.positions.length,index);
  const heading = make("header","token-heading");
  const title = make("h3","token-title","Token ");
  title.append(highlight(context.pieces[position]));
  heading.append(title,make("span","token-meta",`ID ${count.format(tokenId)} · Position ${position+1} · ${names[row.domain] || row.domain}`));
  const tip = collection === "train"
    ? "Centered ICA coefficients from the historical equal-norm training archive."
    : "Natural SGD activations from the seven-domain scan.";
  const results = make("section");
  results.append(make("h4","subheading","Combined effects"),
    make("p","panel-summary",`Ranked by the sum of all 256 axis contributions across ${count.format(probes.length)} probe positions.`));
  const loading = make("p","loading","Loading the matching probe contexts…");
  results.append(loading);
  panel.replaceChildren(make("p","panel-kicker","TRAINING TOKEN DECOMPOSITION"),heading,
    make("p","panel-summary",tip),tokenPicker(context,row,position,collection),weightsPanel(parts.weights),results);
  const cards = await evidence(parts,probes,{positive:"Most positive effects",negative:"Most negative effects"},
    collection === "scan");
  if (renderVersion === version) loading.replaceWith(cards);
}

async function render() {
  const version = ++renderVersion;
  const token = state.view === "tokens";
  for (const [id, selected] of [["nav-tokens",token],["nav-axes",!token]]) {
    const nav = document.getElementById(id);
    if (selected) nav.setAttribute("aria-current","page");
    else nav.removeAttribute("aria-current");
  }
  panel.setAttribute("aria-busy","true");
  try {
    renderMap();
    if (token) await renderToken(version);
    else await renderAxis(version);
  } catch (error) {
    if (version === renderVersion) {
      panel.replaceChildren(make("p","error",error.message),button("Retry",render));
    }
  } finally {
    if (version === renderVersion) panel.setAttribute("aria-busy","false");
  }
}

window.addEventListener("hashchange",applyRoute);
window.addEventListener("popstate",applyRoute);
load("manifest.json").then(manifest => {
  state.manifest = manifest;
  if (["#explorer", "#method"].includes(location.hash)) render();
  else applyRoute();
}).catch(error => {
  panel.replaceChildren(make("p","error",error.message));
  panel.setAttribute("aria-busy","false");
});
