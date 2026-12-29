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
    // The other language ranks lower. The shown_in filter below keeps only its
    // pages that have no translation yet.
    // Pagefind skips a merge whose path matches the primary index, so this one is absolute.
    await pagefind.mergeIndex(new URL(params.bundle, location.href).href, {
      language: params.otherLang,
      indexWeight: 0.2,
    });
    return pagefind;
  })();
  return engine;
};

const render = (items) => {
  results.replaceChildren(...items.map((item) => {
    const row = document.createElement("li");
    const link = document.createElement("a");
    link.href = item.url;
    const lang = new URL(item.url, location.href).pathname.startsWith("/es/") ? "es" : "en";
    link.textContent = item.meta.title + (lang === params.lang ? "" : ` (${lang.toUpperCase()})`);
    const text = document.createElement("p");
    // Pagefind escapes the page text and adds only <mark>.
    text.innerHTML = item.excerpt;
    row.append(link, text);
    return row;
  }));
};

let turn = 0;
let shownQuery = "";
let openWhenReady = false;
const openFirst = () => results.querySelector("a")?.click();
const search = async () => {
  const query = input.value.trim();
  const mine = ++turn;
  openWhenReady = false;
  if (!query) {
    status.textContent = "";
    results.replaceChildren();
    shownQuery = "";
    return;
  }
  status.textContent = params.loading;
  try {
    const pagefind = await load();
    const found = await pagefind.debouncedSearch(query, { filters: { shown_in: params.lang } }, 150);
    if (!found || mine !== turn) return;
    const items = await Promise.all(found.results.slice(0, 8).map((r) => r.data()));
    if (mine !== turn) return;
    status.textContent = items.length ? "" : params.none;
    render(items);
    shownQuery = query;
    if (openWhenReady) openFirst();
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
// The dialog's own padding also reports the dialog as target, so compare positions.
const isOutside = ({ clientX, clientY }) => {
  const box = dialog.getBoundingClientRect();
  return clientX < box.left || clientX > box.right || clientY < box.top || clientY > box.bottom;
};
let pressedOutside = false;
dialog.addEventListener("pointerdown", (event) => { pressedOutside = isOutside(event); });
dialog.addEventListener("click", (event) => {
  if (event.target === dialog && pressedOutside && isOutside(event)) dialog.close();
});
dialog.querySelector("form").addEventListener("submit", (event) => {
  // Enter opens the first result; the close button closes the dialog.
  if (event.submitter && document.activeElement !== input) return;
  event.preventDefault();
  if (shownQuery === input.value.trim()) openFirst(); else openWhenReady = true;
});
document.addEventListener("keydown", (event) => {
  if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
    event.preventDefault();
    if (dialog.open) dialog.close(); else open();
  }
});
