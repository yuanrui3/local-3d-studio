// Each tile is an actual render of the frozen field at a five-degree camera step.
function createOrbit(panel, capture) {
  const canvas = document.createElement('canvas');
  canvas.width = 320;
  canvas.height = 438;
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', capture + ' reconstruction. Use the angle slider to rotate.');
  const controls = document.createElement('div');
  controls.className = 'orbit-controls';
  const play = document.createElement('button');
  play.type = 'button';
  play.textContent = 'Play';
  const slider = document.createElement('input');
  slider.type = 'range';
  slider.min = 0;
  slider.max = 71;
  slider.value = 0;
  slider.setAttribute('aria-label', capture + ' camera angle');
  const angle = document.createElement('output');
  const status = document.createElement('p');
  status.setAttribute('role', 'status');
  status.textContent = 'Loading rotation…';
  panel.append(canvas, controls, status);
  controls.append(play, slider, angle);
  play.disabled = slider.disabled = true;
  const sheet = new Image();
  const ctx = canvas.getContext('2d');
  let frame = 0, timer = null, drag = null;
  function show(index) {
    frame = (index % 72 + 72) % 72;
    slider.value = frame;
    angle.value = frame * 5 + '°';
    slider.setAttribute('aria-valuetext', frame * 5 + ' degrees');
    if (sheet.naturalWidth) {
      ctx.drawImage(sheet, (frame % 8) * 320, Math.floor(frame / 8) * 438,
        320, 438, 0, 0, 320, 438);
    }
  }
  function stop() {
    clearInterval(timer);
    timer = null;
    play.textContent = 'Play';
  }
  sheet.onload = () => {
    if (sheet.width !== 2560 || sheet.height !== 3942 || !ctx) { sheet.onerror(); return; }
    play.disabled = slider.disabled = false;
    status.hidden = true;
    show(0);
  };
  sheet.onerror = () => {
    status.textContent = 'The rotation could not load. The held views and comparison figure are available above.';
    canvas.hidden = controls.hidden = true;
  };
  sheet.src = capture + '/orbit-frames.webp';
  play.addEventListener('click', () => {
    if (timer !== null) { stop(); return; }
    play.textContent = 'Pause';
    timer = setInterval(() => show(frame + 1), 100);
  });
  slider.addEventListener('input', () => { stop(); show(Number(slider.value)); });
  canvas.addEventListener('pointerdown', event => {
    if (slider.disabled || event.button !== 0) return;
    stop();
    canvas.setPointerCapture(event.pointerId);
    drag = { x:event.clientX, frame };
  });
  canvas.addEventListener('pointermove', event => {
    if (drag) show(drag.frame + Math.round((event.clientX - drag.x) / 5));
  });
  canvas.addEventListener('lostpointercapture', () => { drag = null; });
  document.addEventListener('visibilitychange', () => { if (document.hidden) stop(); });
  return stop;
}

for (const section of document.querySelectorAll('main > section')) {
  const modes = section.querySelector('.mode-controls');
  const pairs = section.querySelector('.pairs');
  const orbit = section.querySelector('.orbit');
  const outlineControl = section.querySelector('.outline-control');
  const outlineToggle = outlineControl.querySelector('input');
  const outlines = section.querySelectorAll('.fit-outline');
  function updateOutlines() {
    for (const outline of outlines) outline.hidden = !outlineToggle.checked;
  }
  outlineToggle.addEventListener('change', updateOutlines);
  updateOutlines();
  let stopOrbit;
  modes.hidden = false;
  for (const button of modes.querySelectorAll('button')) {
    button.addEventListener('click', () => {
      const rotate = button.dataset.mode === 'orbit';
      if (rotate && !stopOrbit) stopOrbit = createOrbit(orbit, section.id);
      if (!rotate && stopOrbit) stopOrbit();
      orbit.hidden = !rotate;
      pairs.hidden = rotate;
      outlineControl.hidden = rotate;
      for (const option of modes.querySelectorAll('button')) {
        option.setAttribute('aria-pressed', String(option === button));
      }
    });
  }
}
