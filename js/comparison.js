// A single transport in seconds. Stop at the end of the shortest clip.
(() => {
  const app = window.NextGAN;
  const { one, all, data, escapeHtml, icon, choose, progress } = app;
  app.initComparison = () => {
    const grid = one("#compare-grid"),
      bar = one("#compare-progress"),
      toggle = one("#play-all");
    const options = one("#scene-options"),
      info = one("#compare-info");
    let clips = [],
      playing = false,
      generation = 0,
      frame,
      fraction = 0,
      length = 0,
      active,
      loading = false;
    function paint(value) {
      fraction = Math.min(1, Math.max(0, value));
      progress(bar, Math.round(1000 * fraction));
      const current = (fraction * length).toFixed(1);
      one("#compare-time").textContent = length
        ? current + " / " + length.toFixed(1) + " s"
        : "0.0 s";
      bar.setAttribute(
        "aria-valuetext",
        length ? current + " s" : Math.round(fraction * 100) + "%",
      );
    }
    function pause() {
      ++generation;
      cancelAnimationFrame(frame);
      clips.forEach((v) => v.pause());
      playing = loading = false;
      toggle.disabled = false;
      toggle.innerHTML = icon("play") + "Play all";
    }
    function follow() {
      if (!playing) return;
      const t = clips[0].currentTime;
      if (t >= length - 0.02 || clips.some((v) => v.ended)) {
        pause();
        paint(1);
        return;
      }
      for (const v of clips.slice(1)) {
        if (!v.seeking && Math.abs(v.currentTime - t) > 0.105)
          v.currentTime = t;
      }
      paint(t / length);
      frame = requestAnimationFrame(follow);
    }
    function mediaReady(v) {
      if (v.readyState >= 2) return Promise.resolve();
      return new Promise((resolve, reject) => {
        const end = () => {
          v.removeEventListener("loadeddata", ok);
          v.removeEventListener("error", bad);
          clearTimeout(timeout);
        };
        const ok = () => {
            end();
            resolve();
          },
          bad = () => {
            end();
            reject(new Error("Media unavailable"));
          };
        const timeout = setTimeout(bad, 18000);
        v.addEventListener("loadeddata", ok);
        v.addEventListener("error", bad);
        if (!v.hasAttribute("src") || v.error) {
          v.preload = "auto";
          v.src = v.dataset.src;
          v.load();
        }
      });
    }
    async function run(start) {
      const runId = ++generation;
      const group = clips;
      const target = grid.getBoundingClientRect();
      if (start && (target.top < 60 || target.bottom > innerHeight))
        grid.scrollIntoView({ block: "center" });
      loading = true;
      toggle.disabled = true;
      toggle.textContent = "Loading…";
      try {
        await Promise.all(group.map(mediaReady));
        if (generation !== runId) return;
        length = Math.min(...group.map((v) => v.duration));
        group.forEach((v) => {
          v.currentTime = fraction * length;
        });
        loading = false;
        if (start) {
          await Promise.all(group.map((v) => v.play()));
          if (generation !== runId) return;
          playing = true;
          toggle.innerHTML = icon("pause") + "Pause";
          follow();
        } else {
          paint(fraction);
          toggle.innerHTML = icon("play") + "Play all";
        }
      } catch {
        if (runId === generation) {
          group.forEach((v) => v.removeAttribute("src"));
          pause();
          toggle.textContent = "Retry";
        }
      } finally {
        if (runId === generation) toggle.disabled = false;
      }
    }
    function playOrPause() {
      if (playing || loading) {
        pause();
        return;
      }
      if (fraction >= 0.995) paint(0);
      run(true);
    }
    function seek(val) {
      paint(val);
      if (!length) {
        if (!loading) run(false);
        return;
      }
      clips.forEach((v) => (v.currentTime = fraction * length));
    }
    toggle.onclick = playOrPause;
    one("#restart-all").onclick = () => {
      pause();
      paint(0);
      run(true);
    };
    bar.oninput = () => seek(Number(bar.value) / 1000);
    function methodLabel(name) {
      const url = app.content.baselines[name];
      return url
        ? '<a href="' +
            escapeHtml(url) +
            '" target="_blank" rel="noopener" title="' +
            escapeHtml(name) +
            ' project page">' +
            escapeHtml(name) +
            icon("external") +
            "</a>"
        : '<span class="ours">' + escapeHtml(name) + "</span>";
    }
    const scores = one("#related-scores");
    scores.addEventListener("click", () => {
      const wan = active === "nextgan";
      one(wan ? '[data-benchmark="wan"]' : '[data-benchmark="h3"]').click();
      if (wan) one('[data-size="14B"]').click();
    });
    function selectScene(scene, button) {
      pause();
      length = 0;
      paint(0);
      choose("[data-scene]", button);
      const portrait = Number(scene.aspectRatio) < 1;
      grid.classList.toggle("portrait", portrait);
      grid.style.setProperty("--ratio", scene.aspectRatio || "1.75");
      grid.innerHTML = scene.methods
        .map(
          (m, i) =>
            '<article><div class="compare-label">' +
            methodLabel(m.name) +
            (active === "nextgan2"
              ? '<button class="track" title="Listen to this track" aria-label="Audio for ' +
                escapeHtml(m.name) +
                '" aria-pressed="false">' +
                icon("muted") +
                "</button>"
              : "") +
            '</div><button class="play-clip" aria-label="Play or pause all clips from ' +
            escapeHtml(m.name) +
            '"><video aria-hidden="true" muted playsinline preload="none" poster="' +
            escapeHtml(m.poster) +
            '" data-src="' +
            escapeHtml(m.video) +
            '"></video></button></article>',
        )
        .join("");
      clips = all("#compare-grid video");
      all(".play-clip").forEach((b) => (b.onclick = playOrPause));
      all(".track").forEach(
        (b, i) =>
          (b.onclick = () => {
            const enable = clips[i].muted;
            clips.forEach((v, k) => {
              v.muted = !enable || k !== i;
              const control = all(".track")[k];
              control.setAttribute("aria-pressed", String(!v.muted));
              control.innerHTML = icon(v.muted ? "muted" : "sound");
            });
            if (enable && !playing && !loading) playOrPause();
          }),
      );
      const budgets = new Set(scene.methods.map((m) => m.nfe));
      info.textContent =
        budgets.size === 1
          ? "Same prompt, " + scene.methods[0].nfe + " steps."
          : "";
    }
    function selectModel(btn) {
      active = btn.dataset.compare;
      choose("[data-compare]", btn);
      scores.textContent =
        active === "nextgan"
          ? "14B scores ↓"
          : "1- and 2-step scores ↓";
      const scenes = data.comparisons[active];
      options.innerHTML = "";
      scenes.forEach((scene, i) => {
        const own = scene.methods.find((m) => m.name.startsWith("NextGAN"));
        const b = document.createElement("button");
        b.dataset.scene = scene.id;
        b.setAttribute("aria-label", scene.title);
        b.innerHTML =
          '<img loading="lazy" src="' + escapeHtml(own.poster) + '" alt="">';
        b.title = scene.title;
        b.onclick = () => {
          selectScene(scene, b);
          // When a landscape shot changes to portrait, keep the controls in reach.
          const section = one("#compare");
          if (b.getBoundingClientRect().bottom > innerHeight ||
              grid.getBoundingClientRect().top < one(".site-header").offsetHeight)
            section.scrollIntoView({ block: "start", behavior: "instant" });
        };
        options.append(b);
      });
      selectScene(scenes[0], options.firstElementChild);
    }
    all("[data-compare]").forEach((b) => (b.onclick = () => selectModel(b)));
    selectModel(one("[data-compare]"));
    new IntersectionObserver(([e]) => {
      if (!e.isIntersecting) pause();
    }).observe(one("#compare"));
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) pause();
    });
    return { pause };
  };
})();
