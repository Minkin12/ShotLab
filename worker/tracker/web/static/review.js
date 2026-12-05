// Session page: Make / Miss / Not a shot buttons, filters, accept-the-rest and missed shots.
// The server sends back the updated report, score and missed-shot list as HTML fragments.

const root = document.getElementById("review");
const API = root.dataset.api;
let currentFilter = "all";

async function post(path, body) {
  const r = await fetch(`${API}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
  if (!r.ok) {
    let message = r.statusText;
    try {
      message = (await r.json()).detail || message;
    } catch (_) {}
    toast(message);
    throw new Error(message);
  }
  return r.json();
}

function cards() {
  return [...document.querySelectorAll(".shot")];
}

function apply(state) {
  for (const card of cards()) {
    const label = state.labels[card.dataset.n] || "";
    card.dataset.label = label;
    card.classList.toggle("changed", !!label && label !== card.dataset.called);
    for (const b of card.querySelectorAll(".btns button")) b.classList.toggle("on", b.dataset.l === label);
  }
  document.getElementById("prog").textContent = `${state.done}/${state.total} reviewed`;
  document.getElementById("progbar").style.width = `${state.total ? (100 * state.done) / state.total : 100}%`;
  document.getElementById("score").innerHTML = state.score_html;
  document.getElementById("report").innerHTML = state.report_html;
  document.getElementById("added").innerHTML = state.added_html;
  filter();
}

function filter() {
  for (const card of cards()) {
    const label = card.dataset.label;
    const called = card.dataset.called;
    const show =
      currentFilter === "all" ||
      (currentFilter === "todo" && !label) ||
      currentFilter === called ||
      (currentFilter === "changed" && label && label !== called);
    card.style.display = show ? "" : "none";
  }
}

document.getElementById("filters").addEventListener("click", (ev) => {
  const chip = ev.target.closest(".chip");
  if (!chip) return;
  currentFilter = chip.dataset.f;
  for (const c of document.querySelectorAll("#filters .chip")) c.classList.toggle("on", c === chip);
  filter();
});

document.getElementById("shots").addEventListener("click", async (ev) => {
  const button = ev.target.closest(".btns button");
  if (!button) return;
  const card = button.closest(".shot");
  const state = await post(`/shots/${card.dataset.n}`, { label: button.dataset.l });
  apply(state);
  toast(state.complete ? "Saved - session scored" : "Saved");
  if (currentFilter === "todo") {
    const next = cards().find((c) => !c.dataset.label);
    if (next) next.scrollIntoView({ behavior: "smooth", block: "start" });
  }
});

document.getElementById("accept").addEventListener("click", async () => {
  const left = cards().filter((c) => !c.dataset.label).length;
  if (!left) {
    toast("Nothing left to review");
    return;
  }
  apply(await post("/accept"));
  toast(`Accepted ${left} shot(s) as called`);
});

document.getElementById("addform").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const form = ev.target;
  apply(await post("/missed", { time: form.time.value, made: form.made.value === "1" }));
  form.time.value = "";
  toast("Added");
});

document.getElementById("added").addEventListener("click", async (ev) => {
  const button = ev.target.closest(".del");
  if (!button) return;
  apply(await post("/missed/delete", { t: parseFloat(button.dataset.t) }));
});
