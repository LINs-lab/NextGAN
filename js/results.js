(() => {
  const app = window.NextGAN;
  const { one, all, choose } = app;
  const { image, wan, h3 } = window.NEXTGAN_SCORES;
  function table(title, heads, rows, rank = false, className = "") {
    // Wan lists methods down the page. H3 lists methods across each metric row.
    const ranked = (scores, metric) =>
      scores.map(Number).sort((a, b) => (metric.includes("↓") ? a - b : b - a));
    const byMetric =
      rank === "pair"
        ? rows.map((r) => ranked(r.slice(1), r[0]))
        : rank
          ? heads.map((h, i) =>
              ranked(
                rows.map((r) => r[i]),
                h,
              ),
            )
          : [];
    return (
      '<div class="table-scroll ' + className + '" tabindex="0" role="region" aria-label="' +
      title +
      '"><table><caption class="sr-only">' +
      title +
      "</caption><thead><tr>" +
      heads.map((h) => '<th scope="col">' + h + "</th>").join("") +
      "</tr></thead><tbody>" +
      rows
        .map(
          (row, j) =>
            '<tr class="' +
            (row[0].startsWith("NextGAN") ? "ours" : "") +
            '">' +
            row
              .map((val, i) => {
                if (!i) return '<th scope="row">' + val + "</th>";
                const position = rank
                  ? byMetric[rank === "pair" ? j : i].indexOf(Number(val))
                  : -1;
                const display =
                  position === 0
                    ? "<strong>" + val + "</strong>"
                    : position === 1 && rank === "pair"
                      ? "<ins>" + val + "</ins>"
                      : val;
                return "<td>" + display + "</td>";
              })
              .join("") +
            "</tr>",
        )
        .join("") +
      "</tbody></table></div>"
    );
  }
  app.initResults = () => {
    const panel = one("#metrics");
    let size = "1.3B";
    function csv(name) {
      return (
        '<a download class="text-link" href="assets/scores/' +
        name +
        '.csv">Download scores ↓</a>'
      );
    }
    function resources(key, scores = "") {
      const [folder, model] = {
        image: ["imagenet", "DiT weights"],
        wan: ["wan", "Wan adapters"],
        h3: ["h3", "H3 adapters"],
      }[key];
      const files = "https://huggingface.co/LINs-lab/NextGAN-Models/tree/main/" + folder;
      const code = "https://github.com/LINs-lab/NextGAN/tree/main/" + folder;
      const markup = '<a class="text-link" href="' + files +
        '" target="_blank" rel="noopener">' + model + ' ↗</a>' +
        '<a class="text-link" href="' + code +
        '" target="_blank" rel="noopener">Code ↗</a></div>';
      return '<div class="model-resources">' + scores + markup;
    }
    function render(key) {
      if (key === "image") {
        const rows = image.map(([m, backbone, fid, step, is, last, file]) => [
          m + '<span class="short-model">' + backbone + '</span>',
          backbone,
          "<strong>" + fid + "</strong>",
          '<a aria-label="Download scores for ' + m + ' ' + backbone + ' at ' + step + '" href="assets/scores/' +
            file +
            '" download title="Download checkpoint scores">' +
            step +
            "</a>",
          is,
          last,
        ]);
        panel.innerHTML =
          table(
            "ImageNet-256",
            [
              "Method",
              "Generator",
              "Best FID ↓",
              "Step",
              "IS ↑",
              "FID at 100K ↓",
            ],
            rows,
            false,
            "image-table",
          ) +
          '<p class="note">One step without classifier-free guidance. IS is reported at the best FID-50K (ADM). Select a step for all checkpoint scores.</p>' + resources(key);
      } else if (key === "wan") {
        const d = wan[size];
        const rows = d["1"].map(([m], i) => [
          m,
          ...["1", "2", "4"].map((n) => d[n][i][3]),
        ]);
        panel.innerHTML =
          '<div class="result-head"><h3>VBench total (%) ↑</h3><div class="switch" role="group" aria-label="Wan model size">' +
          Object.keys(wan)
            .map(
              (s) =>
                '<button data-size="' +
                s +
                '" aria-pressed="' +
                (s === size) +
                '">' +
                s +
                "</button>",
            )
            .join("") +
          "</div></div>" +
          table(
            "Wan2.1 " + size,
            ["Method", "1 NFE", "2 NFE", "4 NFE"],
            rows,
            true,
          ) +
          '<p class="note">The original Wan2.1 model scores ' +
          d["50x2"][0][3] +
          " at 50 × 2 NFE. We evaluated 944 prompts with five 81-frame clips per prompt at 832 × 480.</p>" +
          resources(key, csv("wan-vbench"));
        all("[data-size]").forEach(
          (b) =>
            (b.onclick = () => {
              size = b.dataset.size;
              render("wan");
              one('[data-size="' + size + '"]').focus({ preventScroll: true });
            }),
        );
      } else {
        const video = ["Quality ↑", "Semantic ↑", "Video total (%) ↑"],
          audio = [
            "Production quality ↑",
            "Content enjoyment ↑",
            "Content usefulness ↑",
            "Audio IS ↑",
            "ImageBind ↑",
            "DeSync (s) ↓",
          ];
        const group = (n) => {
          const entries = h3[n];
          return (
            "<div><h3>" +
            n +
            " NFE</h3>" +
            table(
              "MiniMax-H3 at " + n + " NFE",
              ["Metric", ...entries.map((r) => r[0])],
              [...video, ...audio].map((m, i) => [
                m,
                ...entries.map((r) => r[i + 1]),
              ]),
              "pair",
            ) +
            "</div>"
          );
        };
        panel.innerHTML =
          '<div class="h3-tables">' +
          group("1") +
          group("2") +
          "</div>" +
          '<p class="note"><strong>Best</strong> and <ins>second best</ins> per metric. A local video judge evaluated 387 VideoGen-Eval prompts. Both NextGAN2.0 runs use the same 5K EMA checkpoint. We selected the intermediate angle of 1.4 on these prompts.</p>' +
          resources(key, csv("h3-videogen-eval"));
      }
    }
    all("[data-benchmark]").forEach(
      (b) =>
        (b.onclick = () => {
          choose("[data-benchmark]", b);
          render(b.dataset.benchmark);
        }),
    );
    render("image");
  };
})();
