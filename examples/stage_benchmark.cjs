// Usage: node examples/stage_benchmark.cjs stage.html report.json [chrome-executable]
// With STUDIO_SOFTWARE=1 use the software WebGL backend to measure a fallback.
const {chromium} = require('playwright');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');

(async () => {
  const [source, output, executablePath] = process.argv.slice(2);
  const args = ['--enable-precise-memory-info'];
  if (process.env.STUDIO_SOFTWARE === "1") args.push('--enable-unsafe-swiftshader','--use-angle=swiftshader');
  const browser = await chromium.launch({executablePath, headless:true, args});
  try {
    const page = await browser.newPage({offline:true, viewport:{width:1280,height:820}});
    await page.goto(pathToFileURL(path.resolve(source)).href);
    await page.waitForFunction(()=>window.studioStage || document.querySelector('#error').textContent);
    await page.click('#play');
    const results = await page.evaluate(() => {
      const {character} = window.studioStage;
      const canvas = document.createElement("canvas");
      canvas.width = 720; canvas.height = 640;
      const r = new StudioRenderer(canvas), gl = r.gl;
      if (!gl) throw Error('WebGL2 unavailable');
      const info = gl.getExtension("WEBGL_debug_renderer_info");
      const pixel = new Uint8Array(4), samples = [];
      const camera = {target:[0,-.25,0],yaw:.25,pitch:0,scale:290};
      const read = () => gl.readPixels(360,320,1,1,gl.RGBA,gl.UNSIGNED_BYTE,pixel);
      for (const [lod, count] of [["preview",1],["balanced",1],["full",1],["balanced",2]]) {
        const times = [];
        let drawn = 0;
        for (let i=-4; i<15; i++) {
          const begin = performance.now();
          const frames = [character.sample("wave", 1+i*.02, {jawOpen:.18, mouthSmileLeft:.32}, {lod})];
          if (count===2) {
            const other = character.sample("explain", .8+i*.02, {}, {lod});
            other.offset = [.4,0,-.4];
            frames.push(other);
          }
          drawn = r.render(frames,camera);
          read();
          if (i>=0) times.push(performance.now()-begin);
        }
        const sorted = [...times].sort((a,b)=>a-b);
        samples.push({actors:count,lod,submitted:character.meta.levels[lod]*count,last_drawn:drawn,
          median_ms:sorted[7], p90_ms:sorted[13], throughput_fps:times.length*1000/times.reduce((x,y)=>x+y),
          js_heap_snapshot_bytes:performance.memory?.usedJSHeapSize,
          renderer_scratch_bytes:[r.source,r.sorted,r.keys,r.bins].reduce((n,v)=>n+v.byteLength,0), times_ms:times});
      }
      if (gl.getError()!==gl.NO_ERROR) throw Error('WebGL error');
      return {character_id:character.meta.character_id, sha256:character.meta.sha256,
        device:info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
        raster:[720,640], samples, context:"Sample, skin, project, sort, WebGL draw, synchronous one-pixel readback. Four warmups, 15 samples per configuration. No UI or display refresh. JS heap snapshots are browser estimates, not GPU memory or total process usage."};
    });
    results.browser = browser.version();
    fs.writeFileSync(output, JSON.stringify(results, null, 2)+"\n");
    console.log(results.device, results.samples.map(s=>[s.lod,s.actors,s.median_ms,s.throughput_fps]));
  } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exitCode=1;});
