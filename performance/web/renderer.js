"use strict";

// Orthographic camera. The projected covariance is J A C Aᵀ Jᵀ for each splat,
// where A is its blended skin transform. Bin all actors in one depth order.
class StudioRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.bins = new Uint32Array(65536);
    this.gl = canvas.getContext("webgl2", {alpha:true, antialias:false, premultipliedAlpha:true});
    if (this.gl) this.setupGL();
    else this.ctx = canvas.getContext("2d");
  }

  setupGL() {
    const gl = this.gl;
    function shader(type, source) {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, source);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(sh));
      return sh;
    }
    const program = gl.createProgram();
    gl.attachShader(program,shader(gl.VERTEX_SHADER,`#version 300 es
      layout(location=0) in vec2 xy;
      layout(location=1) in vec3 chol;
      layout(location=2) in vec4 rgba;
      uniform vec2 screen;
      out vec2 uv;
      out vec4 tint;
      void main() {
        uv = vec2((gl_VertexID & 1) == 0 ? -3. : 3., gl_VertexID < 2 ? -3. : 3.);
        vec2 p = xy + vec2(chol.x * uv.x, dot(chol.yz, uv));
        gl_Position = vec4((2. * p / screen - 1.) * vec2(1., -1.), 0., 1.);
        tint = rgba;
      }`));
    gl.attachShader(program,shader(gl.FRAGMENT_SHADER,`#version 300 es
      precision highp float;
      in vec2 uv;
      in vec4 tint;
      out vec4 color;
      void main() {
        float r = dot(uv,uv);
        if (r > 9.) discard;
        float a = min(.999, tint.a * exp(-0.5 * r));
        color = vec4(tint.rgb * a, a);
      }`));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    this.screen = gl.getUniformLocation(program,"screen");
    gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());
    for (const [slot, n, offset] of [[0,2,0],[1,3,8],[2,4,20]]) {
      gl.enableVertexAttribArray(slot);
      gl.vertexAttribPointer(slot,n,gl.FLOAT,false,36,offset);
      gl.vertexAttribDivisor(slot,1);
    }
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
    gl.clearColor(0,0,0,0);
  }

  render(frames, camera) {
    const width = this.canvas.width, height = this.canvas.height;
    const total = frames.reduce((n,f) => n+f.count,0);
    if (!this.source || this.keys.length < total) {
      this.keys = new Uint16Array(total);
      this.source = new Float32Array(total*9);
      this.sorted = new Float32Array(total*9);
    }
    this.bins.fill(0);
    let count = 0;
    for (const frame of frames) count = this.project(frame, camera, count);
    let pos = 0;
    for (let i=0; i<this.bins.length; i++) {
      const size = this.bins[i];
      this.bins[i] = pos;
      pos += size;
    }
    for (let i=0; i<count; i++) {
      const to = 9*this.bins[this.keys[i]]++;
      for (let j=0; j<9; j++) this.sorted[to+j] = this.source[i*9+j];
    }
    if (this.gl) {
      const gl = this.gl;
      gl.viewport(0,0,width,height);
      gl.uniform2f(this.screen,width,height);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.bufferData(gl.ARRAY_BUFFER,this.sorted.subarray(0,count*9),gl.DYNAMIC_DRAW);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP,0,4,count);
    } else this.software(count);
    return count;
  }

  project(frame, camera, start) {
    const {matrices:m, xyz, rgb, fields, count} = frame;
    const {bones, weights, covariance:c, opacity, order} = fields;
    const {yaw, pitch, scale, target, exposure=1} = camera;
    const co = Math.cos(yaw), si = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const width = this.canvas.width, height = this.canvas.height;
    const rows = new Float32Array(55*12);
    const offset = frame.offset || [0,0,0];
    for (let i=0; i<660; i+=12) {
      for (let k=i; k<i+4; k++) {
        const x = m[k]   + (k===i+3 ? offset[0]-target[0] : 0);
        const y = m[k+4] + (k===i+3 ? offset[1]-target[1] : 0);
        const z = m[k+8] + (k===i+3 ? offset[2]-target[2] : 0);
        rows[k]   = (x*co-z*si)*scale;
        rows[k+4] = ((x*si+z*co)*sp-y*cp)*scale;
        rows[k+8] = (x*si+z*co)*cp+y*sp;
      }
    }
    const a = new Float64Array(12), data = this.source;
    const slots = bones.length / order.length;
    for (let number=0; number<count; number++) {
      const id = order[number], p = id*3, slot = id*slots, k = id*6;
      if (opacity[id] < .003) continue;
      const i0 = 12*bones[slot], i1 = 12*bones[slot+1], i2 = 12*bones[slot+2], i3 = 12*bones[slot+3];
      const w0 = weights[slot], w1 = weights[slot+1], w2 = weights[slot+2], w3 = weights[slot+3];
      for (let j=0; j<12; j++) a[j]=rows[i0+j]*w0+rows[i1+j]*w1+rows[i2+j]*w2+rows[i3+j]*w3;
      for (let b=slot+4; b<slot+slots && weights[b]>0; b+=4) {
        const j0=12*bones[b], j1=12*bones[b+1], j2=12*bones[b+2], j3=12*bones[b+3];
        const v0=weights[b], v1=weights[b+1], v2=weights[b+2], v3=weights[b+3];
        for (let j=0; j<12; j++) a[j]+=rows[j0+j]*v0+rows[j1+j]*v1+rows[j2+j]*v2+rows[j3+j]*v3;
      }
      const x = xyz[p], y = xyz[p+1], z = xyz[p+2];
      const u = a[0]*x+a[1]*y+a[2]*z+a[3]+width*.5;
      const v = a[4]*x+a[5]*y+a[6]*z+a[7]+height*.5;
      const depth = a[8]*x+a[9]*y+a[10]*z+a[11];
      const px = a[0]*c[k]+a[1]*c[k+1]+a[2]*c[k+2];
      const py = a[0]*c[k+1]+a[1]*c[k+3]+a[2]*c[k+4];
      const pz = a[0]*c[k+2]+a[1]*c[k+4]+a[2]*c[k+5];
      const xx = px*a[0]+py*a[1]+pz*a[2]+.3;
      const xy = px*a[4]+py*a[5]+pz*a[6];
      const yy = a[4]*a[4]*c[k]+a[5]*a[5]*c[k+3]+a[6]*a[6]*c[k+5]
               +2*(a[4]*a[5]*c[k+1]+a[4]*a[6]*c[k+2]+a[5]*a[6]*c[k+4])+.3;
      const radius = 3*Math.sqrt(Math.max(xx, yy));
      if (u < -radius || v < -radius || u > width+radius || v > height+radius) continue;
      const bin = Math.min(65535,Math.max(0,Math.floor(depth*4096+32768)));
      this.bins[bin]++;
      this.keys[start] = bin;
      const dest = start++*9;
      data[dest] = u; data[dest+1] = v;
      data[dest+2] = Math.sqrt(xx);
      data[dest+3] = xy/data[dest+2];
      data[dest+4] = Math.sqrt(Math.max(.001,yy-data[dest+3]**2));
      for (let j=0; j<3; j++) data[dest+5+j] = Math.max(0,Math.min(1,rgb[p+j]*exposure));
      data[dest+8] = opacity[id];
    }
    return start;
  }

  software(count) {
    const w = this.canvas.width, h = this.canvas.height;
    const pixels = this.ctx.createImageData(w,h);
    const out = pixels.data, data = this.sorted;
    for (let i=0; i<count*9; i+=9) {
      const [x,y,a,b,c] = data.subarray(i,i+5);
      const rx = 3*a, ry = 3*Math.hypot(b,c);
      for (let row=Math.max(0,Math.floor(y-ry));row<=Math.min(h-1,y+ry);row++) {
        for (let col=Math.max(0,Math.floor(x-rx));col<=Math.min(w-1,x+rx);col++) {
          const u = (col+.5-x)/a, v = (row+.5-y-b*u)/c;
          const radius = u*u+v*v;
          if (radius>9) continue;
          const j = 4*(row*w+col);
          const alpha = data[i+8]*Math.exp(-.5*radius);
          const keep = out[j+3]/255*(1-alpha), sum = alpha+keep;
          for (let k=0;k<3;k++) out[j+k] = (255*data[i+5+k]*alpha+keep*out[j+k])/sum;
          out[j+3] = 255*sum;
        }
      }
    }
    this.ctx.putImageData(pixels,0,0);
  }
}
if (typeof window !== "undefined") window.StudioRenderer = StudioRenderer;
