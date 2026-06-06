// app/static/app.js
// Migraine-friendly micro-interactions (subtle, no flashing)

(function () {
  // Button ripple
  document.addEventListener("click", (e) => {
    const btn = e.target.closest(".btn");
    if (!btn) return;

    // reduced motion? don't animate
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduce) return;

    const rect = btn.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    btn.style.setProperty("--rx", `${x}px`);
    btn.style.setProperty("--ry", `${y}px`);
    btn.classList.remove("ripple");
    // force reflow
    void btn.offsetWidth;
    btn.classList.add("ripple");
  });

  // Tiny toast helper (optional)
  window.softToast = function (msg) {
    let t = document.querySelector(".toast");
    if (!t) return;
    t.textContent = msg;
    t.classList.add("show");
    setTimeout(() => t.classList.remove("show"), 1800);
  };
})();
