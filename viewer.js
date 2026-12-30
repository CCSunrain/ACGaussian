// Teatime, LERF. Sample of Gaussian centers with SH DC color, decoded-feature
// cluster ID, opacity and a stable random seed. The palette is illustrative.
(() => {
  const stage = document.querySelector("#stage"),
    canvas = document.querySelector("#world");
  const buttons = [...document.querySelectorAll("[data-field]")];
  function bindModes(update) {
    buttons.forEach(
      (btn) =>
        (btn.onclick = () => {
          buttons.forEach((el) => el.setAttribute("aria-pressed", String(el === btn)));
          update(Number(btn.dataset.field));
        }),
    );
  }
  function fallback() {
    stage.classList.remove("ready");
    stage.classList.add("static");
    const rgb = new Image();
    rgb.src = "assets/teatime-rgb.webp";
    rgb.alt = "";
    rgb.className = "rgb-poster";
    canvas.before(rgb);
    const setMode = (mode) => (stage.dataset.view = String(mode));
    bindModes(setMode);
    setMode(buttons.find((btn) => btn.getAttribute("aria-pressed") === "true").dataset.field);
  }
  const gl = canvas.getContext("webgl", {
    antialias: false,
    alpha: true,
    premultipliedAlpha: true,
    preserveDrawingBuffer: true,
  });
  if (!gl || !window.cloudData) {
    fallback();
    return;
  }
  const raw = atob(window.cloudData);
  delete window.cloudData;
  const data = Uint8Array.from(raw, (c) => c.charCodeAt(0));
  const palette = [
    "8076ff",
    "ff603b",
    "33c2fe",
    "ff8a46",
    "fa5269",
    "48ffdb",
    "6461eb",
    "ff497a",
    "d9fc79",
    "ffda69",
    "ffbc41",
    "cb88ff",
    "ff2963",
    "ff70af",
    "ff864d",
    "7ebaff",
    "ff973f",
    "56d2ff",
  ];
  const base = [
    0.74, 0.31, 0.75, 0.79, 0.53, 0.81, 0.74, 0.28, 0.47, 0.83, 0.55, 0.58, 0.32, 0.56, 0.56, 0.5, 0.44,
    0.77,
  ];
  const colors = palette
    .map(
      (str, i) =>
        "if(abs(tag.x-" +
        i +
        ".0)<.5) { accent=vec3(" +
        str
          .match(/../g)
          .map((s) => (parseInt(s, 16) / 255).toFixed(4))
          .join(",") +
        "); mean=" +
        base[i] +
        "; }",
    )
    .join("\n");
  const vertex = `
 attribute vec3 xyz, rgb, tag;
 uniform vec2 angles, frame;
 uniform float mode, pass;
 varying vec4 shade;
 void main(){
    vec3 pos=xyz/7200.0;
    float seed=tag.z/255., weight=tag.y/255.;
    vec2 c=cos(angles),s=sin(angles);
    vec3 p=vec3(c.x*pos.x+s.x*pos.z,pos.y,c.x*pos.z-s.x*pos.x);
    p.yz=mat2(c.y,s.y,-s.y,c.y)*p.yz;
    float scale=frame.x/(9.9*(1.0-p.z/17.0));
    vec2 ndc=(p.xy*scale+vec2(0.,-frame.y*.02))*2./frame;
    float bright=dot(rgb,vec3(.28,.58,.14));
    vec3 accent=vec3(.9);
    float mean=.6;
    ${colors}
    float v=clamp(bright/mean,.08,1.65);
    vec3 col=accent*pow(v,1.32)*.90;
    col+=vec3(.95,.88,1.)*max(0.,v-1.)*.78;
    col+=vec3(.23,.32,.45)*max(0.,pos.y)*.075;
    vec3 natural=pow(rgb,vec3(.76))*1.15;
    float mask=mode>1.5?smoothstep(-.008,.008,ndc.x):mode;
    col=mix(natural,col,mask);
    float fade=smoothstep(-2.6,-.45,pos.y);
    float size=scale*.033*(.45+seed*.64+weight*.39);
    float alpha=clamp((weight*.8+.32)*fade,.0,1.);
    if(pass>0.5){
       vec3 delta=fract(sin(pos*20.57+vec3(seed))*3452.1)-.5;
       ndc+=delta.xy*(.25+1.2*seed*seed);
       size=scale*(.011+.02*seed);
       alpha=.6*weight*(1.-smoothstep(.5,.99,length(ndc)));
       col=mix(accent,vec3(.8,.9,1.),seed*.7);
    }
    gl_Position=vec4(ndc,-p.z*.1,1.);
    gl_PointSize=max(1.,size);
    shade=vec4(col,alpha);
 }`;
  const fragment = `
 precision mediump float;
 varying vec4 shade;
 void main(){
    float d=length(gl_PointCoord-.5);
    if(d>.49||shade.a<.045)discard;
    float a=shade.a*(1.-smoothstep(.21,.5,d));
    gl_FragColor=vec4(shade.rgb*a,a);
 }`;
  const program = gl.createProgram();
  for (const [type, src] of [
    [gl.VERTEX_SHADER, vertex],
    [gl.FRAGMENT_SHADER, fragment],
  ]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, src);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      fallback();
      console.warn(gl.getShaderInfoLog(shader));
      return;
    }
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    fallback();
    return;
  }
  gl.useProgram(program);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
  for (const [name, type, norm, offset] of [
    ["xyz", gl.SHORT, false, 0],
    ["rgb", gl.UNSIGNED_BYTE, true, 6],
    ["tag", gl.UNSIGNED_BYTE, false, 9],
  ]) {
    const idx = gl.getAttribLocation(program, name);
    gl.enableVertexAttribArray(idx);
    gl.vertexAttribPointer(idx, 3, type, norm, 12, offset);
  }
  const loc = Object.fromEntries(
    ["mode", "pass", "frame", "angles"].map((k) => [k, gl.getUniformLocation(program, k)]),
  );
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  let yaw = -0.08,
    pitch = 0.41,
    mode = 1,
    drag = null;
  function draw() {
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniform2f(loc.angles, yaw, pitch);
    gl.uniform1f(loc.mode, mode);
    gl.disable(gl.DEPTH_TEST);
    gl.uniform1f(loc.pass, 1);
    gl.drawArrays(gl.POINTS, 0, 10500);
    gl.enable(gl.DEPTH_TEST);
    gl.uniform1f(loc.pass, 0);
    gl.drawArrays(gl.POINTS, 0, data.length / 12);
  }
  function resize() {
    const dpr = Math.min(2, Math.max(1.55, window.devicePixelRatio));
    canvas.width = Math.round(canvas.clientWidth * dpr);
    canvas.height = Math.round(canvas.clientHeight * dpr);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.uniform2f(loc.frame, canvas.width, canvas.height);
    draw();
  }
  new ResizeObserver(resize).observe(canvas);
  resize();
  stage.classList.add("ready");
  let raf;
  function move(a, b) {
    yaw += a;
    pitch = Math.min(1.32, Math.max(-0.24, pitch + b));
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(draw);
  }
  canvas.onpointerdown = (e) => {
    if (e.button !== 0) return;
    drag = e;
    canvas.setPointerCapture(e.pointerId);
  };
  canvas.onpointermove = (e) => {
    if (!drag || drag.pointerId !== e.pointerId) return;
    move(
      ((e.clientX - drag.clientX) * 5) / canvas.clientWidth,
      ((e.clientY - drag.clientY) * 3) / canvas.clientHeight,
    );
    drag = e;
  };
  canvas.onlostpointercapture = () => (drag = null);
  const reset = () => {
    cancelAnimationFrame(raf);
    yaw = -0.08;
    pitch = 0.41;
    draw();
  };
  canvas.ondblclick = reset;
  document.querySelector("#reset-view").onclick = reset;
  canvas.onkeydown = (e) => {
    const d = {
      ArrowLeft: [-0.15, 0],
      ArrowRight: [0.15, 0],
      ArrowUp: [0, -0.11],
      ArrowDown: [0, 0.11],
      Home: [0, 0],
    }[e.key];
    if (d) {
      e.preventDefault();
      e.key === "Home" ? reset() : move(...d);
    }
  };
  bindModes((value) => {
    mode = value;
    draw();
  });
  canvas.addEventListener(
    "webglcontextlost",
    () => {
      cancelAnimationFrame(raf);
      fallback();
    },
    { once: true },
  );
  // A short initial orbit stops on interaction. Idle views require no draw loop.
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches && window.scrollY < 100) {
    const start = performance.now();
    function settle(now) {
      const t = Math.min(1, (now - start) / 2000);
      yaw = -0.08 + 0.48 * Math.pow(1 - t, 3);
      pitch = 0.41 + 0.18 * Math.pow(1 - t, 3);
      draw();
      if (t < 1) raf = requestAnimationFrame(settle);
    }
    raf = requestAnimationFrame(settle);
    stage.addEventListener("pointerdown", () => cancelAnimationFrame(raf), { once: true });
  }
})();
