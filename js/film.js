// The overview shares the gallery's modal so the other players respect it.
(() => {
  "use strict";
  const app = window.NextGAN;
  const { one, all, progress, icon } = app;
  app.initFilm = ({ showFilm, close }) => {
    const dialog = one("#demo-dialog");
    const button = one("#watch-overview");
    const movie = one("#film-player");
    const language = one("#film-language");
    const line = one("#film-caption");
    const explore = one("#film-explore");
    const chapters = all(".film-chapters button");
    const captions = window.NEXTGAN_CAPTIONS;
    const isOpen = () => dialog.open && !one("#film-view").hidden;
    const screen = one("#film-screen");
    const toggle = one("#film-toggle");
    const start = one("#film-start");
    const seek = one("#film-seek");
    const time = one("#film-time");
    const speed = one("#film-speed");
    const mute = one("#film-mute");
    const full = one("#film-full");
    const clock = (v) => Math.floor(v / 60) + ":" + String(Math.floor(v % 60)).padStart(2, "0");
    const play = () => movie.play().catch(updateButtons);
    function updateButtons() {
      toggle.innerHTML = icon(movie.paused ? "play" : "pause");
      toggle.setAttribute("aria-label", movie.paused ? "Play video" : "Pause video");
      mute.innerHTML = icon(movie.muted ? "muted" : "sound");
      mute.setAttribute("aria-label", movie.muted ? "Unmute video" : "Mute video");
      speed.textContent = movie.playbackRate + "×";
      speed.setAttribute("aria-label", "Playback speed " + speed.textContent);
      full.setAttribute("aria-label", document.fullscreenElement === screen ? "Exit full screen" : "Full screen");
    }
    start.onclick = movie.onclick = toggle.onclick = () => movie.paused ? play() : movie.pause();
    mute.onclick = () => { movie.muted = !movie.muted; };
    speed.onclick = () => {
      const rates = [1, 1.25, 1.5, 0.75];
      movie.playbackRate = rates[(rates.indexOf(movie.playbackRate) + 1) % rates.length];
    };
    seek.oninput = () => { movie.currentTime = Number(seek.value); };
    full.hidden = !document.fullscreenEnabled && !movie.webkitEnterFullscreen;
    full.onclick = async () => {
      if (document.fullscreenElement === screen) return document.exitFullscreen();
      if (document.fullscreenEnabled) {
        try { await screen.requestFullscreen(); return; } catch { /* iPhone video fullscreen */ }
      }
      movie.webkitEnterFullscreen?.();
    };
    document.addEventListener("fullscreenchange", updateButtons);
    for (const event of ["play", "pause", "volumechange", "ratechange", "emptied"])
      movie.addEventListener(event, updateButtons);
    dialog.addEventListener("keydown", (event) => {
      if (!isOpen() || event.altKey || event.ctrlKey || event.metaKey ||
          event.target.matches("select,input")) return;
      if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
        event.preventDefault();
        const step = event.shiftKey ? 1 / 24 : 5;
        movie.currentTime = Math.max(0, Math.min(114, movie.currentTime +
          (event.key === "ArrowRight" ? step : -step)));
      } else if (event.key.toLowerCase() === "k" ||
          (event.key === " " && !event.target.matches("button,a"))) {
        event.preventDefault();
        toggle.click();
      }
    });
    let active, cue, frame;

    function paint() {
      const t = movie.currentTime;
      progress(seek, t);
      const elapsed = clock(t) + " / 1:54";
      if (time.textContent !== elapsed) {
        time.textContent = elapsed;
        seek.setAttribute("aria-valuetext", elapsed);
      }
      const selected = chapters.findLastIndex((b) => Number(b.dataset.time) <= t);
      if (active !== selected) {
        active = selected;
        chapters.forEach((b, i) => {
          if (i === active) b.setAttribute("aria-current", "time");
          else b.removeAttribute("aria-current");
        });
        const [target, text] = t >= 84 ? ["results", "View results"]
          : t >= 64 ? ["correction", "Try the correction"]
          : ["research", "Explore training"];
        explore.href = "#" + target;
        explore.textContent = text;
      }
      const f = Math.floor(t * 24 + 0.001);
      const row = captions.find(([a, b]) => f >= a && f < b);
      const text = row && language.value !== "off" ? row[language.value === "en" ? 2 : 3] : "";
      if (text !== cue) {
        line.textContent = cue = text;
        line.lang = language.value === "zh" ? "zh-CN" : "en";
      }
    }
    function tick() {
      paint();
      if (!movie.paused && isOpen()) frame = requestAnimationFrame(tick);
    }
    movie.addEventListener("play", () => {
      if (document.activeElement === start) toggle.focus({ preventScroll: true });
      start.hidden = true;
      cancelAnimationFrame(frame);
      tick();
    });
    movie.addEventListener("pause", () => cancelAnimationFrame(frame));
    ["seeking", "seeked", "timeupdate", "ended"].forEach((event) =>
      movie.addEventListener(event, paint),
    );

    // Captions stay outside the frame, even in element fullscreen. On iOS
    // native video fullscreen uses the two tracks embedded in the MP4.
    function syncCaptions() {
      if (!isOpen()) return;
      for (const track of movie.textTracks) {
        if (track.kind !== "subtitles" && track.kind !== "captions") continue;
        const lang = track.language === "zho" ? "zh" : track.language.slice(0, 2);
        track.mode = movie.webkitDisplayingFullscreen && lang === language.value ? "showing" : "disabled";
      }
      line.hidden = language.value === "off";
      paint();
    }
    language.addEventListener("change", syncCaptions);
    movie.addEventListener("loadedmetadata", syncCaptions);
    movie.addEventListener("webkitbeginfullscreen", syncCaptions);
    movie.addEventListener("webkitendfullscreen", syncCaptions);
    for (const b of chapters) b.onclick = () => {
      movie.currentTime = Number(b.dataset.time);
      play();
    };

    function open(autoplay) {
      if (isOpen()) return;
      showFilm();
      movie.poster = "assets/film/cover.jpg";
      movie.src = button.href;
      syncCaptions();
      updateButtons();
      start.hidden = autoplay;
      (autoplay ? toggle : start).focus({ preventScroll: true });
      if (autoplay) play();
    }
    button.addEventListener("click", (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return;
      e.preventDefault();
      history.pushState({ fromOverview: true }, "", "#video");
      open(true);
    });
    explore.addEventListener("click", (e) => {
      e.preventDefault();
      close();
      history.replaceState(null, "", explore.hash);
      if (explore.hash !== "#results") one('[data-series="both"]').click();
      if (explore.hash === "#correction") {
        if (one("#correction").hidden) one("#show-correction").click();
        one("#correction").scrollIntoView({ block: "center" });
      } else one(explore.hash).scrollIntoView({ block: "start" });
    });
    dialog.addEventListener("close", () => {
      if (one("#film-view").hidden) return;
      cancelAnimationFrame(frame);
      if (location.hash === "#video") {
        if (history.state?.fromOverview) history.back();
        else history.replaceState(null, "", location.pathname + location.search);
      }
    });
    function follow() {
      if (location.hash === "#video") open(false);
      else if (isOpen()) close();
    }
    window.addEventListener("hashchange", follow);
    follow();
  };
})();
