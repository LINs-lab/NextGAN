// Clock shared with the two renders of the README field animation.
(() => {
  const app = window.NextGAN;
  const { one, all, choose, progress, icon, content } = app;
  app.initMethods = () => {
    const film = one("#fields"),
      panel = one("#training"),
      stage = one(".field-stage");
    const play = one("#field-play"),
      bar = one("#field-progress"),
      phase = one("#phase"),
      reveal = one("#show-correction"),
      probe = one("#correction");
    const chapters = all("[data-phase]");
    const media = matchMedia("(max-width: 660px)");
    const intro = 0.34,
      cycle = 2.62,
      extra = 3.62;
    const starts = Array.from(
      { length: 9 },
      (_, i) => intro + i * cycle + (i > 2 ? extra : 0),
    );
    let manual = app.prefersReducedMotion,
      visible = false,
      speed = 1,
      expanded = false,
      round = 0,
      previous;
    function update(t = film.currentTime) {
      const i = Math.min(
        7,
        Math.max(
          0,
          starts.findLastIndex((v) => t >= v),
        ),
      );
      const correction =
        i === 2 && t - starts[2] >= 1.84 && t - starts[2] < 5.3;
      const moving = t >= starts[i] + (i === 2 ? 5.3 : 1.68);
      progress(bar, t);

      if (i !== round || !previous)
        choose("[data-round]", all("[data-round]")[i]);
      round = i;
      const chapter =
        t >= starts[8] ? "done" : moving || correction ? "generator" : "critic";
      if (previous !== chapter) {
        for (const b of chapters)
          b.setAttribute("aria-pressed", String(b.dataset.phase === chapter));
        previous = chapter;
      }
      const alt =
        "Round " +
        (i + 1) +
        " of 8, " +
        (correction ? "generator correction" : chapter);
      if (bar.getAttribute("aria-valuetext") !== alt) {
        reveal.classList.toggle("highlight", correction);
        bar.setAttribute("aria-valuetext", alt);
      }
    }
    function load() {
      const suffix = media.matches ? "-mobile" : "";
      const t = film.currentTime;
      film.poster = "assets/fields/training" + suffix + ".jpg";
      film.preload = manual ? "metadata" : "none";
      film.src = "assets/fields/training" + suffix + ".mp4";
      film.playbackRate = speed;
      if (t) film.currentTime = t;
      sync();
    }
    function sync() {
      if (
        !manual &&
        visible &&
        !panel.hidden &&
        !document.hidden &&
        !one("#demo-dialog").open
      ) {
        film.play().catch(syncButton);
      } else film.pause();
    }
    function syncButton() {
      play.innerHTML = icon(film.paused ? "play" : "pause");
      play.setAttribute(
        "aria-label",
        film.paused ? "Play training" : "Pause training",
      );
    }
    function seek(t) {
      manual = true;
      film.pause();
      if (film.readyState < 2) film.preload = "auto";
      film.currentTime = t;
      update();
    }
    function inspect(t) {
      seek(t);
      const rect = stage.getBoundingClientRect();
      if (rect.top < 75 || rect.bottom > innerHeight)
        stage.scrollIntoView({ block: "center" });
    }
    one("#rounds").innerHTML =
      "<span>Round</span>" +
      starts
        .slice(0, 8)
        .map(
          (_, i) =>
            '<button data-round="' +
            i +
            '" aria-label="Round ' +
            (i + 1) +
            '">' +
            (i + 1) +
            "</button>",
        )
        .join("");
    all("[data-round]").forEach(
      (b, i) => (b.onclick = () => inspect(starts[i] + 1.31)),
    );
    for (const b of chapters) {
      b.onclick = () =>
        inspect(
          b.dataset.phase === "critic"
            ? starts[round] + (round === 2 ? 1.61 : 1.31)
            : starts[round + 1] - 0.42,
        );
    }
    function showProbe(open, scroll = true) {
      probe.hidden = !open;
      reveal.setAttribute("aria-expanded", String(open));
      if (open) {
        one("#reset-alpha").click();
        seek(starts[2] + 4.82);
        if (scroll) probe.scrollIntoView({ block: "nearest" });
      }
    }
    reveal.onclick = () => {
      if (!probe.hidden && location.hash === "#correction")
        history.replaceState(null, "", "#research");
      showProbe(probe.hidden);
    };
    bar.oninput = () => seek(Number(bar.value));
    play.onclick = () => {
      manual = !film.paused;
      if (film.ended) film.currentTime = 0;
      sync();
    };
    film.onclick = () => play.click();
    film.onplay = film.onpause = syncButton;
    film.onended = () => {
      manual = true;
      syncButton();
      update();
    };
    // Keep chapter highlighting aligned with the frames, including the short
    // generator phases. Only update DOM when crossing a phase or round.
    let tick;
    function follow(now, meta) {
      update(meta.mediaTime);
      if (!film.paused) tick = film.requestVideoFrameCallback(follow);
    }
    if (film.requestVideoFrameCallback) {
      film.onplaying = () => {
        if (tick != null) film.cancelVideoFrameCallback(tick);
        tick = film.requestVideoFrameCallback(follow);
      };
      film.onseeked = () => update();
    } else film.ontimeupdate = () => update();
    film.onloadedmetadata = () => {
      phase.hidden = true;
      bar.max = film.duration;
      update();
    };
    film.onerror = () => {
      phase.hidden = false;
      phase.textContent =
        "Unable to load the training animation. Select play to retry.";
      syncButton();
    };
    play.addEventListener("click", () => {
      if (film.error) {
        manual = false;
        load();
      }
    });
    one("#speed").onclick = (e) => {
      speed = speed === 1 ? 0.5 : speed === 0.5 ? 1.5 : 1;
      film.playbackRate = speed;
      e.currentTarget.textContent = speed + "×";
      e.currentTarget.setAttribute(
        "aria-label",
        "Playback speed " + speed + "×",
      );
    };
    function enlarge(on) {
      expanded = on;
      stage.classList.toggle("expanded", expanded);
      document.body.classList.toggle("no-scroll", expanded);
      one("#expand-field").setAttribute(
        "aria-label",
        on ? "Exit enlarged view" : "Enlarge animation",
      );
      one("#expand-field").title = on
        ? "Exit enlarged view"
        : "Enlarge animation";
      one("#expand-field").innerHTML = on ? "×" : icon("expand");
      for (const element of all(
        "body > header, main > section:not(#research), #research > :not(#training), #training > :not(.lesson), .lesson-notes, footer",
      ))
        element.inert = expanded;
    }
    one("#expand-field").onclick = () => enlarge(!expanded);
    document.addEventListener("keydown", (e) => {
      if (expanded && e.key === "Escape") enlarge(false);
    });
    function view(b) {
      choose("[data-series]", b);
      const m = content.methods[b.dataset.series];
      panel.hidden = !!m;
      one("#paper-figure").hidden = !m;
      if (m) {
        one("#figure-text").textContent = m.description;
        one("#method-image").alt = m.alt;
        one("#figure-link").href = one("#method-image").src = m.image;
      }
      sync();
    }
    all("[data-series]").forEach((b) => (b.onclick = () => view(b)));
    all("[data-jump-series]").forEach((link) =>
      link.addEventListener("click", () =>
        view(one('[data-series="' + link.dataset.jumpSeries + '"]')),
      ),
    );
    function followAnchor() {
      if (location.hash !== "#correction") return;
      view(one('[data-series="both"]'));
      showProbe(true, false);
      requestAnimationFrame(() =>
        probe.scrollIntoView({ block: "center", behavior: "instant" }),
      );
    }
    window.addEventListener("hashchange", followAnchor);
    media.addEventListener("change", load);
    document.addEventListener("visibilitychange", sync);
    one("#demo-dialog").addEventListener("close", sync);
    new IntersectionObserver(
      ([e]) => {
        visible = e.isIntersecting;
        sync();
      },
      { rootMargin: "-12% 0px -12% 0px" },
    ).observe(stage);
    load();
    if (app.prefersReducedMotion) seek(starts[2] + 1.61);
    update();
    followAnchor();
  };
})();
