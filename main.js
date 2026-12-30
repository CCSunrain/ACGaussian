(() => {
  const $ = (selector) => document.querySelector(selector);
  const all = (selector) => [...document.querySelectorAll(selector)];
  const press = (selector, chosen) =>
    all(selector).forEach((el) => el.setAttribute("aria-pressed", String(el === chosen)));

  const infoBtn = $(".scene-line");
  function info(show) {
    $("#info").hidden = !show;
    infoBtn.setAttribute("aria-expanded", String(show));
  }
  infoBtn.onclick = () => info($("#info").hidden);
  document.addEventListener("click", (e) => {
    if (!infoBtn.contains(e.target)) info(false);
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") info(false);
  });

  const menu = $("#menu"),
    nav = $("#nav");
  function toggleMenu(open) {
    nav.classList.toggle("open", open);
    menu.setAttribute("aria-expanded", String(open));
  }
  menu.onclick = () => toggleMenu(!nav.classList.contains("open"));
  document.addEventListener("click", (event) => {
    if (!menu.contains(event.target)) toggleMenu(false);
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && nav.classList.contains("open")) {
      toggleMenu(false);
      menu.focus();
    }
  });
  const links = all("nav a");
  function highlight() {
    const current =
      window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 3
        ? links.at(-1)
        : links.filter((a) => $(a.hash).getBoundingClientRect().top < 145).at(-1);
    if (!current || current.hasAttribute("aria-current")) return;
    links.forEach((el) => el.removeAttribute("aria-current"));
    current.setAttribute("aria-current", "location");
  }
  addEventListener("scroll", highlight, { passive: true });
  addEventListener("resize", highlight);
  highlight();

  // 3D-OVS evaluation views. Each entry pairs the original query with
  // the source and decoded mask IoU (%) before resampling for display.
  const scenes = [
    {
      id: "room",
      name: "Room",
      view: "00",
      start: 4,
      size: [436.2, 0.58],
      queries: [
        ["Baseball", "baseball", 97.3, 97.5, 67],
        ["Dinosaur", "dinosaur", 83.9, 92.6, 51],
        ["Rabbit", "rabbit", 94.7, 94.6, 79],
        ["Chicken", "shrilling chicken", 92.3, 91.8, 49],
        ["Basket", "weaving basket", 97.1, 96.9, 38],
        ["Wood wall", "wood wall", 50.3, 51.6, 86],
      ],
    },
    {
      id: "sofa",
      name: "Sofa",
      view: "02",
      start: 0,
      size: [675.8, 0.89],
      queries: [
        ["Gundam", "Gundam", 71.7, 73.1, 68],
        ["Pikachu", "Pikachu", 95.1, 95.3, 38],
        ["Xbox controller", "Xbox wireless controller", 90.1, 90.0, 57],
        ["Joy-Con", "a red Nintendo Switch joy-con controller", 95.6, 96.2, 29],
        ["UNO cards", "a stack of UNO cards", 94.3, 93.8, 29],
        ["Sofa", "grey sofa", 75.5, 65.3, 0],
      ],
    },
    {
      id: "snacks",
      name: "Snacks",
      view: "04",
      start: 1,
      size: [767.5, 0.9],
      queries: [
        ["Cola", "Coke Cola", 98.0, 97.9, 56],
        ["Pocky", "Glico Pocky chocolate biscuits sticks box", 98.5, 98.3, 60],
        ["Calculator", "calculator", 98.7, 98.8, 40],
        ["Desktop", "desktop", 94.8, 94.8, 98],
        ["Orange juice", "orange juice drink", 98.7, 98.8, 33],
        ["Pitaya", "pitaya", 98.7, 98.6, 67],
      ],
    },
    {
      id: "office_desk",
      name: "Desk",
      view: "03",
      start: 2,
      size: [636.5, 0.88],
      queries: [
        ["Red Bull", "a can of red bull drink", 97.4, 97.7, 36],
        ["Tissues", "a pack of pocket tissues", 42.3, 41.3, 66],
        ["Keyboard", "a white keyboard", 95.9, 95.8, 65],
        ["Partition", "blue partition", 99.6, 99.6, 28],
        ["Desktop", "desktop", 28.3, 28.3, 69],
        ["Book", "the book of The Unbearable Lightness of Being", 97.8, 98.3, 59],
      ],
    },
  ];
  let scene,
    query,
    left = "rgb",
    map = "heat";
  const split = $("#split");
  split.oninput = () => $("#compare").style.setProperty("--split", split.value + "%");
  function showMaps() {
    const url = (key) =>
      'url("assets/' + scene.id + "/" + key + "-" + query + (map === "mask" ? "-mask" : "") + '.webp")';
    $(".after").style.backgroundImage = url("ac");
    $(".before").style.backgroundImage = left === "src" ? url("src") : "none";
    $("#tag").textContent = left === "src" ? "Source field" : "RGB";
    $(".legend").hidden = map === "mask";
    const [, prompt, from, to] = scene.queries[query];
    $("#query-info").textContent = "“" + prompt + "”";
    $("#iou").textContent = "Mask IoU  " + from.toFixed(1) + "% → " + to.toFixed(1) + "%";
  }

  function selectQuery(index) {
    query = index;
    press("#queries button", $("#queries").children[index]);
    // Reveal the response peak on the right when changing objects.
    if (left === "rgb") split.value = Math.max(14, Math.min(42, scene.queries[index][4] - 12));
    split.oninput();
    showMaps();
  }

  function selectScene(s) {
    scene = s;
    press("#scenes button", $("#scenes").children[scenes.indexOf(s)]);
    $("#scene-id").textContent = "View " + s.view;
    $("#photo").src = "assets/" + s.id + ".webp";
    $("#photo").alt = "3D-OVS " + s.name + ", view " + s.view;
    $("#sizes").innerHTML = s.size[0].toFixed(1) + " MB → <strong>" + s.size[1].toFixed(2) + " MB</strong>";
    $("#queries").replaceChildren(
      ...s.queries.map(([label, prompt], i) => {
        const btn = document.createElement("button");
        btn.textContent = label;
        btn.title = prompt;
        btn.onclick = () => selectQuery(i);
        return btn;
      }),
    );
    selectQuery(s.start);
  }
  scenes.forEach((s) => {
    const btn = document.createElement("button");
    const thumb = new Image();
    thumb.src = "assets/" + s.id + ".webp";
    thumb.alt = "";
    btn.append(thumb, s.name);
    btn.onclick = () => selectScene(s);
    $("#scenes").append(btn);
  });
  all("[data-left]").forEach(
    (btn) =>
      (btn.onclick = () => {
        left = btn.dataset.left;
        press("[data-left]", btn);
        showMaps();
      }),
  );
  all("[data-map]").forEach(
    (btn) =>
      (btn.onclick = () => {
        map = btn.dataset.map;
        press("[data-map]", btn);
        showMaps();
      }),
  );
  selectScene(scenes[0]);

  const dialog = $("#full");
  $("#pipeline").onclick = () => {
    dialog.showModal();
    dialog.scrollTo(0, 0);
  };
  $("#close").onclick = () => dialog.close();
  dialog.onclick = (e) => {
    if (e.target === dialog) dialog.close();
  };

  // Lifted 3DGS* rows only, in paper order. Units: MB, %, %, s.
  const tables = {
    ovs: [
      "Table 3 · 3D-OVS · CLIP + SAM",
      [
        ["Source", 625.9, 86.7, 98.3, null],
        ["PCA", 9.9, 86.8, 100, 1.5],
        ["OPQ", 5.7, 86.2, 99.2, 2.2],
        ["QINCo2-s", 21.6, 87, 100, 792.6],
        ["TurboQuant", 154.6, 87.1, 100, 2.8],
        ["CF³", 3.1, 83.6, 96.7, 2623.9],
        ["ACGaussian", 0.8, 86.2, 100, 779.8],
      ],
    ],
    lerf: [
      "Table 2 · LERF · CLIP + SAM",
      [
        ["Source", 1245.2, 54.2, 83.2, null],
        ["PCA", 19.6, 22.1, 44.3, 2.9],
        ["OPQ", 10.6, 54.5, 79.2, 6.6],
        ["QINCo2-s", 25.9, 53.7, 82.3, 1405.8],
        ["TurboQuant", 288, 54.6, 83.9, 4.7],
        ["CF³", 7.7, 51.1, 75.8, 3493.7],
        ["ACGaussian", 1.9, 54.8, 82.1, 961.7],
      ],
    ],
    lseg: [
      "Table 1 · Replica · LSeg",
      [
        ["Source", 332.7, 75, 93.6, null],
        ["PCA", 5.2, 75.1, 93.5, 1.1],
        ["OPQ", 3.4, 74.6, 93.5, 3.3],
        ["QINCo2-s", 19.3, 75.3, 93.6, 2323.3],
        ["TurboQuant", 81.9, 75.2, 93.6, 1.5],
        ["ACGaussian", 0.5, 74.8, 93.4, 453.9],
      ],
    ],
    maskclip: [
      "Table 1 · Replica · MaskCLIP",
      [
        ["Source", 332.7, 32.5, 42.9, null],
        ["PCA", 5.2, 26.3, 36, 1.2],
        ["OPQ", 3.4, 30.8, 40.7, 2.7],
        ["QINCo2-s", 19.3, 31.4, 41.3, 2186.7],
        ["TurboQuant", 81.9, 32.6, 43, 1.5],
        ["ACGaussian", 0.5, 30.1, 40.1, 445.3],
      ],
    ],
  };
  function setTable(btn) {
    press("[data-table]", btn);
    const key = btn.dataset.table,
      [caption, data] = tables[key];
    const pixel = key === "lseg" || key === "maskclip";
    $("#accuracy").innerHTML = (pixel ? "Pixel" : "Loc.") + " acc. ↑ <small>%</small>";
    $("#protocol").textContent = caption + " · 3DGS* · Four-scene average";
    $("#cf-note").hidden = pixel;
    $("#rows").replaceChildren(
      ...data.map(([name, ...metrics]) => {
        const row = document.createElement("tr");
        if (name === "ACGaussian") row.className = "ours";
        row.insertCell().textContent = name;
        metrics.forEach((n) => (row.insertCell().textContent = n === null ? "—" : n.toFixed(1)));
        const bar = document.createElement("i");
        bar.style.width = (metrics[0] / data[0][1]) * 47 + "%";
        row.cells[1].prepend(bar);
        return row;
      }),
    );
  }
  all("[data-table]").forEach((btn) => (btn.onclick = () => setTable(btn)));
  setTable($("[data-table]"));

  async function copyCitation() {
    const bib = $("#bib");
    try {
      await navigator.clipboard.writeText(bib.textContent);
      return true;
    } catch {
      const range = document.createRange();
      range.selectNodeContents(bib);
      const selection = getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      if (document.execCommand?.("copy")) {
        selection.removeAllRanges();
        return true;
      }
      $("#citation").scrollIntoView();
      return false;
    }
  }
  all("[data-copy]").forEach((btn) => {
    let timer;
    btn.onclick = async () => {
      const success = await copyCitation();
      const label = btn.querySelector("span");
      label.textContent = success ? "Copied!" : "Copy manually";
      $("#status").textContent = success ? "BibTeX copied" : "Copy the selected citation";
      clearTimeout(timer);
      timer = setTimeout(() => (label.textContent = "Copy BibTeX"), 2000);
    };
  });
})();
