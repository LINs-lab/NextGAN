// The orange origin is x_p. Vectors share a scale, including across slider stops.
(() => {
  const { one, progress } = window.NextGAN;
  const { alpha, original, samples, angles, X, Y, scale, delta } =
    window.NEXTGAN_PROBE;
  const plot = one("#vector-plot"),
    slider = one("#alpha");
  const width = delta[0] * scale,
    height = -delta[1] * scale;
  function position(id, x, y) {
    const pt = one(id);
    pt.setAttribute("cx", x);
    pt.setAttribute("cy", y);
  }
  const line = one("#sample-path");
  for (const [name, value] of Object.entries({
    x1: X,
    y1: Y,
    x2: X + width,
    y2: Y + height,
  }))
    line.setAttribute(name, value);
  position("#generated-end", X, Y);
  position("#real-end", X + width, Y + height);
  one("#local-field").innerHTML = angles
    .map((a, i) => {
      const x = (i % 19) * 30 + 15,
        y = Math.floor(i / 19) * 30 + 15;
      return `<path transform="translate(${x} ${y}) rotate(${a})" d="M-7 0H7M3 -3 7 0 3 3"/>`;
    })
    .join("");
  function arrow(id, x, y, dx, dy) {
    const L = Math.hypot(dx, dy),
      head = Math.min(15, L * 0.42);
    const node = one(id);
    const orientation = (Math.atan2(dy, dx) * 180) / Math.PI;
    node.setAttribute(
      "transform",
      `translate(${x} ${y}) rotate(${orientation})`,
    );
    const wing = head * 0.53;
    node.setAttribute(
      "d",
      L < 1.5 ? "" : `M0 0 H${L} m${-head} ${-wing} L${L} 0 l${-head} ${wing}`,
    );
  }
  function draw(a, [u, v, dx, dy]) {
    const angle = Math.atan2(-v, u),
      end = Math.atan2(-v - dy, u + dx);
    const turn = (Math.abs(end - angle) * 180) / Math.PI,
      degrees = turn.toFixed(1) + "°";
    const rad = 42;
    const point = (t) =>
      [X + rad * Math.cos(t), Y + rad * Math.sin(t)].join(" ");
    one("#angle-sector").setAttribute(
      "d",
      `M${X} ${Y} L${point(angle)} A${rad} ${rad} 0 0 ${Number(end > angle)} ${point(end)} Z`,
    );
    arrow("#prediction", X, Y, scale * u, -scale * v);
    arrow("#addition", X + scale * u, Y - scale * v, scale * dx, -scale * dy);
    arrow("#combined", X, Y, scale * (u + dx), -scale * (v + dy));
    position("#query-point", X + a * width, Y + a * height);
    one("#query-point").setAttribute("r", a === 0 || a === 1 ? 4 : 7);
    const pos = a.toFixed(2);
    one("#position").value = pos;
    slider.setAttribute("aria-valuetext", "Alpha " + pos);
    plot.setAttribute(
      "aria-label",
      `The correction turns the predicted vector by ${degrees} at alpha ${pos}`,
    );
    one(".reading").innerHTML =
      a === 1
        ? "The angle is <strong>0.0°</strong>. At the real endpoint, the critic input no longer depends on the generated sample, so the correction vanishes."
        : `The correction turns the prediction by <strong>${degrees}</strong>. The gold arrow accounts for how the critic input would change if the generated endpoint moved.`;
  }
  function reset() {
    progress(slider, Math.round(alpha * 100));
    draw(alpha, original);
  }
  function setStop(n) {
    progress(slider, n);
    draw(n / 100, samples[n]);
  }
  slider.oninput = () => setStop(Number(slider.value));
  function drag(e) {
    if (!plot.hasPointerCapture(e.pointerId)) return;
    const pt = new DOMPoint(e.clientX, e.clientY).matrixTransform(
      plot.getScreenCTM().inverse(),
    );
    setStop(Math.min(100, Math.max(0, Math.round(((pt.x - X) * 100) / width))));
  }
  plot.onpointerdown = (e) => {
    if (!e.isPrimary || e.button !== 0) return;
    plot.setPointerCapture(e.pointerId);
    drag(e);
  };
  plot.onpointermove = drag;
  one("#reset-alpha").onclick = reset;
  reset();
})();
