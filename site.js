(() => {
  const app = window.NextGAN;
  const { one, all } = app;
  const comparison = app.initComparison();
  const modal = app.initDemoDialog({ pauseComparison: comparison.pause });
  app.initHero({ openDemo: modal.open });
  app.initGallery({ openDemo: modal.open, pauseComparison: comparison.pause });
  app.initMethods();
  app.initResults();
  app.initFilm(modal);
  const header = one(".site-header");
  const menu = one(".menu");
  function openMenu(open) {
    header.classList.toggle("open", open);
    menu.setAttribute("aria-expanded", String(open));
  }
  menu.onclick = () => openMenu(menu.getAttribute("aria-expanded") !== "true");
  header
    .querySelectorAll("a")
    .forEach((a) => a.addEventListener("click", () => openMenu(false)));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && header.classList.contains("open")) {
      openMenu(false);
      menu.focus();
    }
  });
  document.addEventListener("click", (e) => {
    if (!header.contains(e.target)) openMenu(false);
  });
  const nav = all(".site-nav a").map((a) => [a, one(a.hash)]);
  function track() {
    header.classList.toggle("raised", scrollY > 38);
    let current = null;
    for (const [a, section] of nav)
      if (section.getBoundingClientRect().top < innerHeight * 0.34) current = a;
    if (innerHeight + scrollY >= document.documentElement.scrollHeight - 4)
      current = nav.at(-1)[0];
    for (const [a] of nav)
      if (a === current) a.setAttribute("aria-current", "location");
      else a.removeAttribute("aria-current");
  }
  addEventListener("scroll", track, { passive: true });
  addEventListener("resize", track);
  track();
  one("#cite").onclick = () => {
    const visible = one("#citation").hidden;
    one("#cite").setAttribute("aria-expanded", String(visible));
    one("#citation").hidden = !visible;
    if (visible) one("#citation").scrollIntoView({ block: "nearest" });
  };
  one("#copy").onclick = async () => {
    const code = one("#citation code");
    try {
      await navigator.clipboard.writeText(code.textContent);
      one("#copy").textContent = "Copied";
    } catch {
      const r = document.createRange();
      r.selectNodeContents(code);
      const s = getSelection();
      s.removeAllRanges();
      s.addRange(r);
      one("#copy").textContent = "Selected · press Ctrl/Cmd+C";
    }
    setTimeout(() => (one("#copy").textContent = "Copy BibTeX"), 2500);
  };
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) all("video").forEach((v) => v.pause());
  });
})();
