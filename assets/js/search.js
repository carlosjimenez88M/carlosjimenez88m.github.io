import * as params from "@params";

const dialog = document.getElementById("search");
const input = document.getElementById("search-input");
const status = dialog.querySelector(".search-status");
const results = dialog.querySelector(".search-results");
let engine;

const load = () => {
  engine ??= (async () => {
    const url = new URL(`${params.bundle}pagefind.js`, location.href).href;
    const pagefind = await import(url);
    // Spanish readers also get the English archive, where most essays live.
    if (params.lang !== params.defaultLang) {
      await pagefind.mergeIndex(params.bundle, { language: params.defaultLang });
    }
    return pagefind;
  })();
  return engine;
};

const render = (items) => {
  results.replaceChildren(...items.map((item) => {
    const row = document.createElement("li");
    const link = document.createElement("a");
    link.href = item.url;
    link.textContent = item.meta.title;
    const text = document.createElement("p");
    // Pagefind escapes the page text and adds only <mark>.
    text.innerHTML = item.excerpt;
    row.append(link, text);
    return row;
  }));
};

let turn = 0;
const search = async () => {
  const query = input.value.trim();
  const mine = ++turn;
  if (!query) {
    status.textContent = "";
    results.replaceChildren();
    return;
  }
  status.textContent = params.loading;
  try {
    const pagefind = await load();
    const found = await pagefind.debouncedSearch(query, {}, 150);
    if (!found || mine !== turn) return;
    const items = await Promise.all(found.results.slice(0, 8).map((r) => r.data()));
    if (mine !== turn) return;
    status.textContent = items.length ? "" : params.none;
    render(items);
  } catch {
    if (mine === turn) status.textContent = params.missing;
  }
};

const open = () => {
  if (dialog.open) return;
  dialog.showModal();
  input.select();
  load().catch(() => { status.textContent = params.missing; });
};

document.querySelectorAll(".search-open").forEach((button) => {
  button.hidden = false;
  button.addEventListener("click", open);
  if (!/Mac|iPhone|iPad/.test(navigator.platform)) button.querySelector("kbd").textContent = "Ctrl K";
});
input.addEventListener("input", search);
dialog.addEventListener("click", (event) => { if (event.target === dialog) dialog.close(); });
dialog.querySelector("form").addEventListener("submit", (event) => {
  // Enter opens the first result; the close button closes the dialog.
  if (event.submitter && document.activeElement !== input) return;
  event.preventDefault();
  results.querySelector("a")?.click();
});
document.addEventListener("keydown", (event) => {
  if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
    event.preventDefault();
    if (dialog.open) dialog.close(); else open();
  }
});
