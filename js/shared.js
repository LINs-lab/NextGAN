// A single namespace for shared data and small DOM utilities.
(() => {
  "use strict";
  const HTML_ENTITIES = {
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  };

  window.NextGAN = {
    data: window.NEXTGAN_DATA,
    content: window.NEXTGAN_CONTENT,
    one: (selector) => document.querySelector(selector),
    all: (selector) => [...document.querySelectorAll(selector)],
    escapeHtml: (value) =>
      String(value ?? "").replace(
        /[&<>"']/g,
        (character) => HTML_ENTITIES[character],
      ),
    seriesLabel: (series) => (series === "nextgan" ? "NextGAN" : "NextGAN2.0"),
    icon: (id) => '<svg aria-hidden="true"><use href="#' + id + '"/></svg>',
    choose(selector, selected) {
      document
        .querySelectorAll(selector)
        .forEach((b) => b.setAttribute("aria-pressed", b === selected));
    },
    progress(input, value) {
      input.value = value;
      input.style.setProperty("--done", (100 * value) / input.max + "%");
    },
    prefersReducedMotion: matchMedia("(prefers-reduced-motion: reduce)")
      .matches,
  };
})();
