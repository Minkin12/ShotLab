// Shared on every page: chart tooltips and the toast message.

// Chart hover: any element with data-tip shows its text next to the pointer (tap on a phone).
(() => {
  const tip = document.getElementById("tip");
  if (!tip) return;
  const show = (ev) => {
    const target = ev.target.closest && ev.target.closest("[data-tip]");
    if (!target) {
      tip.style.opacity = 0;
      return;
    }
    tip.textContent = target.getAttribute("data-tip");
    tip.style.opacity = 1;
    const w = tip.offsetWidth;
    const h = tip.offsetHeight;
    let x = ev.clientX + 14;
    let y = ev.clientY - h - 10;
    if (x + w > innerWidth - 8) x = ev.clientX - w - 14;
    if (y < 8) y = ev.clientY + 16;
    tip.style.left = `${x}px`;
    tip.style.top = `${y}px`;
  };
  document.addEventListener("pointermove", show);
  document.addEventListener("pointerdown", show);
  document.addEventListener("scroll", () => (tip.style.opacity = 0), { passive: true });
})();

// Short message at the bottom of the screen.
function toast(message) {
  const t = document.getElementById("toast");
  t.textContent = message;
  t.classList.add("show");
  clearTimeout(t._hide);
  t._hide = setTimeout(() => t.classList.remove("show"), 1800);
}
