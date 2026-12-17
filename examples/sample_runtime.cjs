"use strict";

// Node half of verify_runtime.py. No browser, native extensions or network required.
const fs = require("node:fs");
const path = require("node:path");
const {performance} = require("node:perf_hooks");
const {createHash, webcrypto} = require("node:crypto");
if (!globalThis.crypto) globalThis.crypto = webcrypto;
const Character = require("../performance/web/runtime.js");
// The production renderer attaches to window, so supply a minimal canvas for its CPU path.
globalThis.window = {};
require("../performance/web/renderer.js");
const Renderer = window.StudioRenderer;
delete globalThis.window;

async function load(root) {
  const read = name => fs.readFileSync(path.join(root, name));
  function bytes(name) {
    const data = read(name);
    return data.buffer.slice(data.byteOffset, data.byteOffset + data.length);
  }
  return Character.load(JSON.parse(read("character.json")), bytes("character.bin"), bytes("motion.json"));
}

function canvas(width, height) {
  const ctx = {
    createImageData: (w, h) => ({data: new Uint8ClampedArray(w * h * 4)}),
    putImageData: image => { ctx.pixels = image.data; }
  };
  return {width, height, getContext: type => type === "2d" ? ctx : null};
}

function occlusion(first, second) {
  // Tint each actor so the front owner can be read back without face segmentation.
  function actor(character, action, channel, depth) {
    const f = character.sample(action, 1.2, {}, {lod: "preview"});
    const rgb = new Float32Array(f.rgb.length);
    for (let i = channel; i < rgb.length; i += 3) rgb[i] = 1;
    return {...f, rgb, offset: [0, 0, depth]};
  }
  const a = actor(first, "idle", 0, 1), b = actor(second, "wave", 2, -1);
  const renderer = new Renderer(canvas(320, 384));
  const results = [];
  for (const yaw of [0, Math.PI]) {
    const draw = frames => {
      renderer.render(frames, {yaw, pitch: 0, scale: 170, target: first.meta.joints[0]});
      return renderer.ctx.pixels;
    };
    const red = draw([a]), blue = draw([b]), ab = draw([a, b]), ba = draw([b, a]);
    const front = yaw === 0 ? 0 : 2;
    let overlap = 0, wrong = 0, orderChanged = 0;
    for (let i = 0; i < ab.length; i += 4) {
      // Ignore uncertain silhouettes. Each isolated actor must be at least 98% opaque.
      if (red[i+3] < 250 || blue[i+3] < 250) continue;
      overlap++;
      if (ab[i+front] <= ab[i+2-front] || ba[i+front] <= ba[i+2-front]) wrong++;
      if (ab[i] !== ba[i] || ab[i+2] !== ba[i+2] || ab[i+3] !== ba[i+3]) orderChanged++;
    }
    results.push({yaw_degrees: Math.round(yaw * 180 / Math.PI), front: front ? "blue" : "red",
                  overlap_pixels: overlap, wrong_front_pixels: wrong, order_changed_pixels: orderChanged});
  }
  return results;
}

function sample(character, request) {
  const {action, seconds, face, lod, pose, matrices} = request;
  const options = {lod, pose};
  if (matrices) options.matrices = new Float32Array(matrices.flat(2));
  return character.sample(action, seconds, face, options);
}

async function main() {
  const config = JSON.parse(fs.readFileSync(0, "utf8"));
  const character = await load(config.root);
  const second = config.other ? await load(config.other) : character;
  const checks = {};
  for (const [key, folder] of Object.entries(config.invalid_packages)) {
    try { await load(folder); checks[key] = false; } catch { checks[key] = true; }
  }
  const pose = character.pose("idle", 0);
  pose.rotation[4][1] = NaN;
  const invalid = {...config.invalid_controls, nonfinite_rotation: {pose},
                   nonfinite_expression: {face: {jawOpen: NaN}}, nonfinite_time: {seconds: Infinity}};
  for (const [key, request] of Object.entries(invalid)) {
    try { sample(character, request); checks[key] = false; } catch { checks[key] = true; }
  }

  const frames = [];
  const renderer = new Renderer(canvas(config.camera.size, config.camera.size));
  const fd = fs.openSync(config.output, "wx");
  try {
    for (const request of config.samples) {
      const begin = performance.now();
      const f = sample(character, request);
      const ids = f.fields.order.subarray(0, f.count);
      const points = new Float32Array(6 * f.count);
      for (let row = 0; row < ids.length; row++) {
        const id = ids[row];
        points.set(Character.point(f, id), 6 * row);
        for (let j = 0; j < 3; j++) {
          points[6*row+3+j] = Math.max(0, Math.min(1, f.rgb[3*id+j]));
        }
      }
      const probeMs = performance.now() - begin;
      // Production projection, before sorting, for all splats above the opacity cutoff.
      renderer.source = new Float32Array(f.count * 9);
      renderer.keys = new Uint16Array(f.count);
      renderer.bins.fill(0);
      const visible = renderer.project(f, config.camera, 0);
      const projected = renderer.source.subarray(0, visible * 9);
      const hash = createHash("sha256");
      for (const array of [ids, points, projected]) {
        const bytes = Buffer.from(array.buffer, array.byteOffset, array.byteLength);
        hash.update(bytes);
        fs.writeFileSync(fd, bytes);
      }
      frames.push({count: f.count, visible, joints: f.joints, hash: hash.digest("hex"),
                   ballOpacity: f.pose?.ballOpacity ?? 0, ball: f.pose?.ball ?? null,
                   probe_ms: probeMs});
    }
  } finally {
    fs.closeSync(fd);
  }
  console.log(JSON.stringify({node: process.version, frames, checks, occlusion: occlusion(character, second)}));
}
main().catch(error => { console.error(error); process.exitCode = 1; });
