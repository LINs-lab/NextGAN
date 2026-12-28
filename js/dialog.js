// Shared video dialog, original prompt and focus restoration.
(() => {
  "use strict";
  const app = window.NextGAN;
  const { data, one, all, seriesLabel } = app;
  app.initDemoDialog = function initDemoDialog({ pauseComparison }) {
    let demoOpener = null;
    const dialog = one("#demo-dialog");
    function present(isFilm) {
      demoOpener = document.activeElement;
      pauseComparison();
      all("video").forEach((v) => v.pause());
      one("#film-view").hidden = !isFilm;
      one(".dialog-layout").hidden = isFilm;
      dialog.classList.toggle("is-film", isFilm);
      dialog.setAttribute("aria-labelledby", isFilm ? "film-title" : "demo-title");
      one(".dialog-close").setAttribute("aria-label", isFilm ? "Close video" : "Close demo");
      dialog.showModal();
      dialog.scrollTop = 0;
      document.body.classList.add("no-scroll");
    }
    function openDemo(id) {
      const s = data.gallery.find((s) => s.id === id);
      one("#demo-dialog details").open = false;
      one("#demo-title").textContent = s.title;
      one("#demo-series").textContent = seriesLabel(s.series);
      one("#demo-meta").textContent =
        `${s.model} · ${s.nfe} NFE${s.conditioning ? " · " + (s.conditioning === "first-frame-only" ? "Image-to-video" : "Text-to-video") : ""}${s.split ? " · " + s.split : ""}`;
      one("#demo-prompt").textContent = s.prompt;
      const credit = one("#prompt-credit");
      credit.replaceChildren();
      if (s.credit) {
        const link = document.createElement("a");
        link.textContent = s.credit.text;
        link.href = s.credit.url;
        link.title = s.credit.locator;
        link.className = "text-link";
        link.target = "_blank";
        link.rel = "noopener";
        credit.append(link);
        if (s.credit.license) {
          const license = link.cloneNode();
          license.textContent = "CC BY 4.0";
          license.href = s.credit.license;
          credit.append(license);
        }
      }
      one("#demo-video").classList.toggle("wide-clip", s.previewRatio === 1.75);
      one("#demo-video").src = s.video;
      one("#demo-video").poster = s.poster;
      one("#demo-video").muted = !s.audio;
      one("#demo-download").href = s.video;
      present(false);
      one("#demo-video")
        .play()
        .catch(() => {});
    }
    function closeDemo() {
      one("#demo-dialog").close();
    }
    one(".dialog-close").addEventListener("click", closeDemo);
    one("#demo-dialog").addEventListener("click", (e) => {
      if (e.target === one("#demo-dialog")) {
        const r = e.target.getBoundingClientRect();
        if (
          e.clientX < r.left ||
          e.clientX > r.right ||
          e.clientY < r.top ||
          e.clientY > r.bottom
        )
          closeDemo();
      }
    });
    one("#demo-dialog").addEventListener("close", () => {
      const video = one(dialog.classList.contains("is-film") ? "#film-player" : "#demo-video");
      video.pause();
      video.removeAttribute("src");
      video.load();
      document.body.classList.remove("no-scroll");
      demoOpener?.focus({ preventScroll: true });
    });
    return { open: openDemo, showFilm: () => present(true), close: closeDemo };
  };
})();
