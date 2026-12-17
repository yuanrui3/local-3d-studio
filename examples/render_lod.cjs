"use strict";

// Compare fixed cameras with the actual portable software renderer.
const fs = require("node:fs");
const path = require("node:path");
if (!globalThis.crypto) globalThis.crypto = require("node:crypto").webcrypto;
const Character = require("../performance/web/runtime.js");
globalThis.window = {};
require("../performance/web/renderer.js");
const Renderer = window.StudioRenderer;
delete globalThis.window;

function score(reference, result, hands, face) {
  const bins = {};
  for (const key of ["actor", "hands", "face", "other"]) {
    bins[key] = {pixels: 0, rgb_mae_255: 0, alpha_mae_255: 0, lost_opaque_pixels: 0};
  }
  function add(bin, color, alpha, lost) {
    bin.pixels++;
    bin.rgb_mae_255 += color;
    bin.alpha_mae_255 += alpha;
    if (lost) bin.lost_opaque_pixels++;
  }
  for (let i=0; i<reference.length; i+=4) {
    const a = reference[i+3], b = result[i+3];
    if (a < 26) continue;
    let error = 0;
    for (let j=0; j<3; j++) {
      // Composite straight RGB over light gray before evaluating visibility.
      error += Math.abs(a*(reference[i+j]-240) - b*(result[i+j]-240)) / (3 * 255);
    }
    const alpha = Math.abs(a-b), lost = a >= 192 && b < 128;
    add(bins.actor, error, alpha, lost);
    const region = hands[i+3] >= 26 ? "hands" : face[i+3] >= 26 ? "face" : "other";
    add(bins[region], error, alpha, lost);
  }
  for (const bin of Object.values(bins)) {
    if (!bin.pixels) throw Error("Empty mask");
    bin.rgb_mae_255 /= bin.pixels;
    bin.alpha_mae_255 /= bin.pixels;
  }
  return bins;
}

async function main() {
  const config = JSON.parse(fs.readFileSync(0,"utf8"));
  function buffer(p) {
    const data = fs.readFileSync(p);
    return data.buffer.slice(data.byteOffset, data.byteOffset+data.length);
  }
  const file = name => path.join(config.package, name);
  const meta = JSON.parse(fs.readFileSync(file("character.json")));
  const actor = await Character.load(meta, buffer(file("character.bin")), buffer(file("motion.json")));
  const width=960, height=681;
  const ctx = {createImageData: (w,h) => ({data:new Uint8ClampedArray(w*h*4)}),
               putImageData: img => { ctx.pixels = img.data; }};
  const renderer = new Renderer({width,height,getContext: kind => kind === "2d" ? ctx : null});
  const floor = Math.min(meta.joints[10][1],meta.joints[11][1]) - .039;
  const span = meta.joints[15][1] + .185 - floor;
  const expression = {mouthSmileLeft:.75,mouthSmileRight:.75,browInnerUp:.14,browOuterUpLeft:.14,
    browOuterUpRight:.14,cheekSquintLeft:.3,cheekSquintRight:.3};
  const f = actor.sample("wave",1.41,expression);
  const original = new Uint32Array(buffer(config.original));
  const labels = new Uint8Array(buffer(config.labels));
  const hands = original.filter(id => labels[id] === 1), face = original.filter(id => labels[id] === 2);
  const methods = {current:original};
  for (const [method,p] of Object.entries(config.orders)) methods[method] = new Uint32Array(buffer(p));
  const scores = [];
  for (const [yaw,pitch] of [[-.23,.06],[.62,-.05],[-1.06,.09]]) {
    const camera = {target:[0,floor+span*.5,0], yaw, pitch, scale:Math.min(height/(span*1.19),width/1.52),
                    exposure:1.18};
    function render(order, count) {
      // Keep the entire permutation for the renderer's storage-stride calculation.
      const frame = {...f, count, fields:{...f.fields,order}};
      renderer.render([frame],camera);
      return ctx.pixels;
    }
    function isolated(ids) {
      const order = new Uint32Array(original.length);
      order.set(ids);
      return render(order,ids.length);
    }
    const reference = render(original,original.length);
    const handMask = isolated(hands), faceMask = isolated(face);
    const row = {camera,methods:{}, evaluation_only:yaw===-1.06};
    for (const [name,order] of Object.entries(methods)) {
      const image = render(order,meta.levels.balanced);
      row.methods[name] = score(reference,image,handMask,faceMask);
      if (name === "visibility") {
        const reordered = render(order,order.length);
        row.new_full_vs_original_full = score(reference,reordered,handMask,faceMask);
        row.new_balanced_vs_new_full = score(reordered,image,handMask,faceMask);
      }
    }
    scores.push(row);
  }
  console.log(JSON.stringify(scores));
}
main().catch(error => { console.error(error); process.exitCode = 1; });
