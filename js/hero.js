// Featured-video selection, motion preference and viewport playback.
(() => {
  "use strict";
  const app = window.NextGAN;
  const { data, content, one, all, escapeHtml, prefersReducedMotion } = app;
  app.initHero = function initHero({ openDemo }) {
    const featuredSamples = content.featuredSampleIds.map((id) =>
      data.gallery.find((sample) => sample.id === id),
    );
    const audio = one("#feature-audio");
    let featuredIndex = 0,
      motionEnabled = !prefersReducedMotion,
      inView = false,
      loadFailed = false;
    const hero = one("#top"),
      stage = one(".hero-stage"),
      featureVideo = one("#feature-video"),
      motionButton = one("#feature-motion");

    function syncMotionButton() {
      const label = loadFailed
        ? "Retry background video"
        : featureVideo.paused
          ? "Play background video"
          : "Pause background video";
      motionButton.innerHTML = app.icon(
        loadFailed ? "back" : featureVideo.paused ? "play" : "pause",
      );
      motionButton.setAttribute("aria-label", label);
      motionButton.title = label;
    }
    function syncPlayback() {
      const canPlay =
        motionEnabled &&
        inView &&
        !document.hidden &&
        !one("#demo-dialog").open;
      if (canPlay && !loadFailed) {
        if (featureVideo.paused) featureVideo.play().catch(syncMotionButton);
      } else {
        featureVideo.pause();
      }
    }
    function chooseFeature(index) {
      featuredIndex = index;
      const sample = featuredSamples[index];
      featureVideo.pause();
      loadFailed = false;
      featureVideo.hidden = false;
      // Keep a separate still visible during loading, autoplay rejection or decode failure.
      stage.style.backgroundImage = `url(${JSON.stringify(sample.poster)})`;
      featureVideo.poster = sample.poster;
      featureVideo.autoplay = false;
      featureVideo.defaultMuted = true;
      featureVideo.muted = true;
      syncAudio();
      one("#feature-picks").style.setProperty("--played", "0");
      featureVideo.src = sample.video;
      featureVideo.load();
      hero.dataset.sample = sample.series;
      one("#feature-title").textContent = sample.title;
      all(".feature-pick").forEach((button, i) => {
        button.classList.toggle("selected", i === index);
        button.setAttribute("aria-pressed", i === index);
      });
      syncMotionButton();
      syncPlayback();
    }
    function syncAudio() {
      const muted = featureVideo.muted;
      audio.innerHTML = app.icon(muted ? "muted" : "sound");
      audio.setAttribute("aria-pressed", !muted);
      audio.setAttribute("aria-label", muted ? "Unmute video" : "Mute video");
      audio.title = muted ? "Unmute video" : "Mute video";
    }
    audio.addEventListener("click", () => {
      featureVideo.muted = !featureVideo.muted;
      syncAudio();
      if (!featureVideo.muted && featureVideo.paused) {
        motionEnabled = true;
        syncPlayback();
      }
    });
    featureVideo.addEventListener("timeupdate", () => {
      const t = featureVideo.currentTime / featureVideo.duration || 0;
      one("#feature-picks").style.setProperty("--played", t);
    });
    one("#feature-picks").innerHTML = featuredSamples
      .map(
        (sample, i) => /* HTML */ `
          <button
            class="feature-pick"
            data-feature="${i}"
            aria-label="Show ${escapeHtml(sample.title)}"
            aria-pressed="${i === 0}"
          >
            <img src="${escapeHtml(sample.poster)}" alt="" />
          </button>
        `,
      )
      .join("");
    all("[data-feature]").forEach((button) =>
      button.addEventListener("click", () =>
        chooseFeature(Number(button.dataset.feature)),
      ),
    );
    one("#feature-open").addEventListener("click", () =>
      openDemo(featuredSamples[featuredIndex].id),
    );
    featureVideo.addEventListener("play", syncMotionButton);
    featureVideo.addEventListener("pause", syncMotionButton);
    featureVideo.addEventListener("canplay", syncPlayback);
    featureVideo.addEventListener("error", () => {
      loadFailed = true;
      featureVideo.hidden = true;
      syncMotionButton();
    });
    motionButton.addEventListener("click", () => {
      motionEnabled = featureVideo.paused || loadFailed;
      if (loadFailed) chooseFeature(featuredIndex);
      else syncPlayback();
    });
    // Resume after returning to the tab or dismissing a sample, while respecting manual pause.
    document.addEventListener("visibilitychange", syncPlayback);
    window.addEventListener("pageshow", syncPlayback);
    one("#demo-dialog").addEventListener("close", syncPlayback);
    const featureObserver = new IntersectionObserver(
      (entries) => {
        inView =
          entries[0].isIntersecting &&
          (entries[0].intersectionRatio ?? 1) >= 0.2;
        if (!inView) {
          featureVideo.muted = true;
          syncAudio();
        }
        syncPlayback();
      },
      { threshold: [0, 0.2] },
    );
    chooseFeature(0);
    featureObserver.observe(hero);
  };
})();
