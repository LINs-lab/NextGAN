// Both collections retain the native aspect ratios, including portraits.
(() => {
  const { one, all, data, escapeHtml, icon, prefersReducedMotion } =
    window.NextGAN;
  window.NextGAN.initGallery = ({ openDemo, pauseComparison }) => {
    const grid = one("#gallery-grid");
    const controls = all("[data-collection]");
    const watch = window.NextGAN.initWatch(pauseComparison, openDemo);
    const render = (button) => {
      const focus = button.dataset.collection === "watch";
      const community = button.dataset.collection === "community";
      const items = data.gallery.filter(
        (s) => (s.collection || "studio") === button.dataset.collection,
      );
      window.NextGAN.choose("[data-collection]", button);
      grid.querySelectorAll("video").forEach((v) => v.pause());
      grid.replaceChildren();
      grid.hidden = focus;
      watch.show(focus);
      if (focus) {
        one("#gallery-note").textContent =
          "NextGAN2.0 on MiniMax-H3 turns text into video and stereo audio in four steps.";
        return;
      }
      one("#gallery-note").textContent = community
        ? `NextGAN2.0 on MiniMax-H3 generated video and stereo audio together in four steps. All ${items.length} clips use seed 42.`
        : "Open a MiniMax-H3 clip to see its prompt and sampling steps.";
      const columns = community ? 4 : 3;
      for (let i = 0; i < items.length; i += columns) {
        const row = document.createElement("div");
        row.className = "gallery-row";
        if (community) row.classList.add("community-row");
        grid.append(row);
        for (const s of items.slice(i, i + columns)) {
          const b = document.createElement("button");
          const ratio = Number(s.previewRatio) || 1.75;
          b.className = "demo-open " + (ratio > 1 ? "landscape" : "portrait");
          b.dataset.demo = s.id;
          if (community) {
            b.id = s.id.slice("community-".length);
            if (location.hash === "#" + b.id)
              b.setAttribute("aria-current", "location");
          }
          b.setAttribute(
            "aria-label",
            "Play " + s.title + ", " + s.nfe + " steps",
          );
          b.style.setProperty("--ratio", ratio);
          b.innerHTML =
            '<img loading="lazy" alt="" src="' +
            escapeHtml(s.poster) +
            '"><span class="circle">' +
            icon("play") +
            '</span><span class="step-label">' +
            (community
              ? icon("sound") + escapeHtml(s.title)
              : s.nfe + " steps") +
            "</span>";
          b.onclick = () => openDemo(s.id);
          let v;
          b.onpointerenter = () => {
            if (prefersReducedMotion || !matchMedia("(hover: hover)").matches)
              return;
            if (!v) {
              v = document.createElement("video");
              v.muted = true;
              v.loop = true;
              v.playsInline = true;
              v.poster = s.poster;
              v.src = s.video;
              v.setAttribute("aria-hidden", "true");
              b.querySelector("img").after(v);
            }
            v.play().catch(() => {});
          };
          b.onpointerleave = () => {
            if (!v) return;
            v.pause();
            v.remove();
            v.removeAttribute("src");
            v.load();
            v = null;
          };
          row.append(b);
        }
      }
    };
    controls.forEach((button) => {
      button.onclick = () => render(button);
    });
    const followClip = () => {
      const id = location.hash.slice(1);
      if (watch.has(id)) {
        if (one("#watch").hidden) render(controls[0]);
        watch.select(id);
        one("#gallery").scrollIntoView({ block: "start", behavior: "instant" });
      }
    };
    render(controls[0]);
    followClip();
    window.addEventListener("hashchange", followClip);
  };
})();
