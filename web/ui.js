// Page polish only (no recognition logic): smooth scroll, hero hand, count-up stats, scroll reveal, card spotlight.
const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;

// Lenis smooth scroll (vendored, window.Lenis)
if (window.Lenis && !reduce) {
  const lenis = new window.Lenis({ lerp: 0.1 });
  const raf = (t) => { lenis.raf(t); requestAnimationFrame(raf); };
  requestAnimationFrame(raf);
  document.querySelectorAll('a[href^="#"]').forEach((a) => a.addEventListener("click", (e) => {
    e.preventDefault(); lenis.scrollTo(a.getAttribute("href") === "#top" ? 0 : a.getAttribute("href"), { offset: -70 });
  }));
}

// Reveal on scroll + count-up numbers
const fmt = (el, v) => {
  const d = +el.dataset.count % 1 ? 1 : 0;
  el.textContent = (el.dataset.prefix || "") + v.toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d }) + (el.dataset.suffix || "");
};
const io = new IntersectionObserver((es) => es.forEach((e) => {
  if (!e.isIntersecting) return;
  e.target.classList.add("in"); io.unobserve(e.target);
  if (e.target.dataset.count) {
    const end = +e.target.dataset.count, t0 = performance.now(), dur = reduce ? 1 : 1400;
    const step = (t) => { const k = Math.min(1, (t - t0) / dur); fmt(e.target, end * (1 - Math.pow(1 - k, 3))); if (k < 1) requestAnimationFrame(step); };
    requestAnimationFrame(step);
  }
}), { threshold: 0.15 });
document.querySelectorAll(".reveal").forEach((el, i) => { el.style.transitionDelay = `${(i % 4) * 90}ms`; io.observe(el); });
document.querySelectorAll("[data-count]").forEach((el) => io.observe(el));

// When the hero is off-screen, stop its animations so the GPU is free for the camera models
new IntersectionObserver(([e]) => document.body.classList.toggle("heroOff", !e.isIntersecting)).observe(document.querySelector(".hero"));

// Spotlight that follows the mouse on cards
addEventListener("pointermove", (e) => {
  const c = e.target.closest?.(".spot"); if (!c) return;
  const r = c.getBoundingClientRect();
  c.style.setProperty("--mx", `${e.clientX - r.left}px`); c.style.setProperty("--my", `${e.clientY - r.top}px`);
});

// Hero: a real hand skeleton (landmarks extracted from the dataset photos) morphing between letters
const HAND = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
const cv = document.getElementById("heroHand");
if (cv) fetch("hero_hands.json").then((r) => r.json()).then((poses) => {
  const g = cv.getContext("2d"), keys = Object.keys(poses), W = cv.width, H = cv.height;
  let i = 0, t0 = performance.now();
  const ease = (k) => k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2;
  function frame(t) {
    if (document.body.classList.contains("heroOff")) { t0 = t; return requestAnimationFrame(frame); }
    const k = Math.min(1, (t - t0) / 900), a = poses[keys[i]], b = poses[keys[(i + 1) % keys.length]], e = ease(k);
    const pts = a.map(([x, y], j) => [W / 2 + (x + (b[j][0] - x) * e) * W * 0.62, H / 2 + (y + (b[j][1] - y) * e) * H * 0.62]);
    const bob = reduce ? 0 : Math.sin(t / 900) * 6;
    g.clearRect(0, 0, W, H);
    g.lineWidth = 2; g.strokeStyle = "#ffffff38";
    for (const [p, q] of HAND) { g.beginPath(); g.moveTo(pts[p][0], pts[p][1] + bob); g.lineTo(pts[q][0], pts[q][1] + bob); g.stroke(); }
    pts.forEach(([x, y], j) => {
      const tip = [4, 8, 12, 16, 20].includes(j);
      g.beginPath(); g.arc(x, y + bob, tip ? 7 : 4.5, 0, 7); g.fillStyle = tip ? "#d4ff3f" : "#ededee"; g.fill();
      if (tip) { g.beginPath(); g.arc(x, y + bob, 14, 0, 7); g.strokeStyle = "#d4ff3f33"; g.stroke(); g.strokeStyle = "#ffffff38"; }
    });
    if (k >= 1 && t - t0 > 2300) { i = (i + 1) % keys.length; t0 = t; document.getElementById("heroLetter").textContent = keys[(i + 1) % keys.length]; }
    requestAnimationFrame(frame);
  }
  document.getElementById("heroLetter").textContent = keys[1];
  requestAnimationFrame(frame);
});
