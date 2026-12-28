// Spotlight plays the original MP4s. The text beside each shot is sampled
// verbatim from its prompt. The short number selects the sentence to quote.
(() => {
  "use strict";
  const { data, one, icon, prefersReducedMotion } = window.NextGAN;
  const sequence = [
    ["H74", 2], ["H77", 1], ["H55", 1], ["H45", 0], ["H82", 2],
    ["H91", 2], ["H79", 0], ["H50", 1], ["H02", 0], ["H61", 0],
    ["H85", 0], ["H08", 0], ["H43", 1], ["H09", 1], ["H83", 0],
    ["H54", 2], ["H57", 0], ["H71", 1], ["H73", 2], ["H56", 1],
  ];
  const clips = sequence.map(([code, sentence]) => {
    const item = data.gallery.find((s) => s.id === "community-" + code);
    const [first, sound, music] = item.prompt.split("\n");
    const shot = first.replace(/^.*?\[Shot 1\] /, "");
    const quote = shot.split(/(?<=\.) +/)[sentence];
    const soundscape = sound?.replace(/^overall_soundscape: /, "");
    const score = music?.replace(/^non_diegetic_music: /, "");
    return { ...item, code, quote, shot, soundscape, score };
  });

  window.NextGAN.initWatch = (pauseComparison, openDemo) => {
    const view = one("#watch");
    const stage = one(".watch-stage");
    const film = one("#watch-film");
    const play = one("#watch-play");
    const surface = one("#watch-surface");
    const sound = one("#watch-sound");
    const bar = one("#watch-seek");
    const wave = one(".watch-wave");
    const heard = one("#heard rect");
    const time = one("#watch-time");
    const details = one("#watch-details");
    const options = one("#watch-options");
    const auto = one("#watch-auto");
    const full = one("#watch-full");
    const raw = one("#watch-raw");
    const formatted = one("#watch-prompt");
    const original = one("#watch-original");
    const expand = one("#watch-expand");
    const duration = 124 / 24;
    let index = 0;
    let advancing = !prefersReducedMotion;
    let wantsPlay = !prefersReducedMotion;
    let visible = false;
    let frame = 0;
    let version = 0;
    let scrubbing = false;
    const number = (n) => String(n).padStart(2, "0");
    const wrap = (n) => (n + clips.length) % clips.length;
    const onScreen = () => !view.hidden && !document.hidden && !one("#demo-dialog").open &&
      (visible || document.fullscreenElement === stage || film.webkitDisplayingFullscreen);

    function progress(t = film.currentTime) {
      const f = Math.min(1, Math.max(0, t / duration));
      bar.value = Math.round(f * 1000);
      heard.setAttribute("width", String(640 * f));
      wave.style.setProperty("--t", f * 100 + "%");
      const label = t.toFixed(1) + " / " + duration.toFixed(1) + " s";
      if (time.textContent !== label) {
        time.textContent = label;
        bar.setAttribute("aria-valuetext", label);
      }
    }
    function follow() {
      if (film.paused || film.ended) return;
      progress();
      frame = requestAnimationFrame(follow);
    }
    function updatePlayer() {
      const running = !film.paused && !film.ended;
      const label = film.error ? "Retry" : running ? "Pause" : "Play";
      play.innerHTML = icon(film.error ? "back" : running ? "pause" : "play");
      play.setAttribute("aria-label", label);
      surface.setAttribute("aria-label", label + " " + clips[index].title);
      surface.classList.toggle("playing", running);
      cancelAnimationFrame(frame);
      if (running) follow();
    }
    function excerpt() {
      const clip = clips[index];
      const hasSoundText = clip.soundscape && clip.soundscape !== "N/A";
      const listen = !film.muted && hasSoundText;
      const cue = one("#watch-cue");
      cue.textContent = !full.hidden ? clip.code : !hasSoundText ? "Prompt" :
        listen ? "Sound prompt" : "Visual prompt";
      cue.classList.toggle("listening", Boolean(listen && full.hidden));
      one("#watch-excerpt").textContent =
        "“" + (listen ? clip.soundscape : clip.quote) + "”";
    }
    function updateSound(muted) {
      film.muted = muted;
      sound.innerHTML = muted
        ? icon("sound") + "<span>Play with sound</span>"
        : icon("muted") + "<span>Mute sound</span>";
      sound.title = muted ? "Replay from the start with audio" : "Mute sound";
      sound.setAttribute("aria-pressed", String(!muted));
      excerpt();
    }
    function ensureSource() {
      if (!film.hasAttribute("src") || film.error) {
        film.src = clips[index].video;
        film.load();
      }
    }
    function sync() {
      if (!onScreen() || !wantsPlay || scrubbing) {
        film.pause();
        return;
      }
      ensureSource();
      if (!film.paused) return;
      const attempt = version;
      film.play().catch(() => {
        if (attempt === version && film.paused) updatePlayer();
      });
    }
    function playOrPause() {
      pauseComparison();
      wantsPlay = film.paused;
      sync();
    }
    function setAuto(value) {
      advancing = value;
      auto.setAttribute("aria-checked", String(value));
    }
    function showPrompt(open) {
      full.hidden = !open;
      one("#watch-queue").hidden = open;
      details.setAttribute("aria-expanded", String(open));
      details.firstChild.nodeValue = open ? "Hide prompt " : "Full prompt ";
      showOriginal(false);
      excerpt();
      full.scrollTop = 0;
    }
    function showOriginal(active) {
      raw.hidden = !active;
      formatted.hidden = active;
      original.setAttribute("aria-expanded",String(active));
      original.textContent = active ? "Show formatted prompt" : "Show exact input";
    }
    original.onclick = () => {
      showOriginal(raw.hidden);
      full.scrollTop = 0;
    };

    // Keep keyboard focus on a stable thumbnail even when the queue advances.
    const thumbnails = Array.from({length: 4}, (_, i) => {
      const b = document.createElement("button");
      b.innerHTML = '<img alt="" loading="lazy"><span></span>';
      b.addEventListener("click", () => navigate(i + 1));
      options.appendChild(b);
      return b;
    });
    function select(n) {
      version++;
      index = wrap(n);
      const clip = clips[index];
      film.pause();
      film.removeAttribute("src");
      film.poster = clip.poster;
      film.load();
      film.setAttribute("aria-label", clip.title);
      const segments = window.NEXTGAN_WAVES[clip.code].map((level, i) => {
        const h = Math.max(1, level * .18);
        return "M" + (4*i+2) + " " + (20-h) + "V" + (20+h);
      });
      one("#amplitude").setAttribute("d", segments.join(""));
      progress(0);
      one("#watch-index").innerHTML =
        "<b>" + number(index + 1) + "</b> &nbsp;/&nbsp; " + clips.length;
      one("#watch-title").textContent = clip.title;
      excerpt();
      one("#watch-download").href = clip.video;
      raw.textContent = clip.prompt;
      formatted.replaceChildren();
      original.hidden = !clip.soundscape;
      for (const [label, text] of [["Scene", clip.shot], ["Sound", clip.soundscape], ["Music", clip.score]]) {
        if (!text || text === "N/A") continue;
        const line = document.createElement("p");
        const heading = document.createElement("strong");
        heading.textContent = label;
        line.append(heading, text);
        formatted.append(line);
      }
      showOriginal(false);
      one("#watch-settings").textContent =
        "NextGAN2.0 · " + clip.model + " · " + clip.nfe + " NFE · " + clip.split;
      const credit = one("#watch-credit");
      credit.replaceChildren();
      function addLink(text, url) {
        const link = document.createElement("a");
        link.className = "text-link";
        link.textContent = text + " ↗";
        link.href = url;
        link.target = "_blank";
        link.rel = "noopener";
        link.title = clip.credit.locator;
        credit.append(link);
      }
      addLink(clip.credit.text, clip.credit.url);
      if (clip.credit.license) addLink("CC BY 4.0", clip.credit.license);
      thumbnails.forEach((b, i) => {
        const upNext = clips[wrap(index + i + 1)];
        b.dataset.clip = upNext.code;
        b.querySelector("img").src = upNext.poster;
        b.querySelector("span").textContent = upNext.title;
        b.setAttribute("aria-label", "Play " + upNext.title);
      });
      updatePlayer();
      sync();
    }
    function navigate(delta) {
      pauseComparison();
      wantsPlay = true;
      showPrompt(false);
      select(index + delta);
      if (stage.getBoundingClientRect().top < 0)
        stage.scrollIntoView({ block: "start", behavior: "instant" });
    }

    surface.onclick = play.onclick = playOrPause;
    sound.onclick = () => {
      if (!film.muted) return updateSound(true);
      pauseComparison();
      updateSound(false);
      wantsPlay = true;
      ensureSource();
      film.currentTime = 0;
      sync();
    };
    one("#watch-prev").onclick = () => navigate(-1);
    one("#watch-next").onclick = () => navigate(1);
    auto.onclick = () => setAuto(!advancing);
    details.onclick = () => showPrompt(full.hidden);
    bar.addEventListener("pointerdown", () => {
      scrubbing = true;
      film.pause();
    });
    const finishSeek = () => {
      if (!scrubbing) return;
      scrubbing = false;
      sync();
    };
    window.addEventListener("pointerup", finishSeek);
    window.addEventListener("pointercancel", finishSeek);
    bar.oninput = () => {
      const t = Math.min(duration - 1/24, duration * bar.valueAsNumber / 1000);
      ensureSource();
      film.currentTime = t;
      progress(t);
    };
    bar.onchange = finishSeek;
    film.addEventListener("seeked", () => progress());
    film.addEventListener("play", updatePlayer);
    film.addEventListener("pause", updatePlayer);
    film.addEventListener("error", updatePlayer);
    film.addEventListener("ended", () => {
      if (!onScreen() || !wantsPlay || scrubbing) return;
      const choosing = options.matches(":hover") && matchMedia("(hover: hover)").matches;
      if (advancing && full.hidden && !choosing && !options.matches(":focus-visible, :has(:focus-visible)")) {
        select(index + 1);
      } else {
        film.currentTime = 0;
        sync();
      }
    });
    expand.onclick = async () => {
      try {
        if (document.fullscreenElement === stage) await document.exitFullscreen();
        else if (stage.requestFullscreen && document.fullscreenEnabled)
          await stage.requestFullscreen();
        else if (film.webkitEnterFullscreen) {
          ensureSource();
          film.webkitEnterFullscreen();
        } else openDemo(clips[index].id);
      } catch {
        openDemo(clips[index].id);
      }
    };
    document.addEventListener("fullscreenchange", () => {
      const label = document.fullscreenElement === stage ? "Exit full screen" : "Full screen";
      expand.title = label;
      expand.setAttribute("aria-label", label);
    });
    view.addEventListener("keydown", (event) => {
      if (event.target === bar || event.altKey || event.ctrlKey || event.metaKey) return;
      if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
        event.preventDefault();
        navigate(event.key === "ArrowRight" ? 1 : -1);
      }
    });
    document.addEventListener("visibilitychange", sync);
    document.addEventListener("play", (event) => {
      if (event.target.closest("#compare-grid, #demo-dialog") && !view.hidden) {
        film.pause();
        updateSound(true);
      }
    }, true);
    one("#demo-dialog").addEventListener("close", sync);
    new IntersectionObserver(([entry]) => {
      visible = entry.intersectionRatio >= .35;
      if (!onScreen()) updateSound(true);
      sync();
    }, {threshold: [0, .35]}).observe(one(".watch-screen"));

    setAuto(advancing);
    updateSound(true);
    select(0);
    return {
      has: (code) => clips.some(c => c.code === code),
      select(code) {
        setAuto(false);
        showPrompt(false);
        wantsPlay = !prefersReducedMotion;
        select(clips.findIndex(c => c.code === code));
      },
      show(active) {
        view.hidden = !active;
        if (!active) updateSound(true);
        sync();
      }
    };
  };
})();
