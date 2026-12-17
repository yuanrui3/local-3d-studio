"use strict";

// Browser and Node share the same typed-array character. No reconstruction dependencies.
class StudioCharacter {
  static vector(v, length) {
    if ((!Array.isArray(v) && !ArrayBuffer.isView(v)) || v.length !== length) return false;
    for (let i=0; i<length; i++) if (!Number.isFinite(v[i])) return false;
    return true;
  }

  static async load(meta, data, motion) {
    if (meta.schema !== "local-3d-studio/character-v1") throw Error("Unknown character schema");
    for (const [filename, bytes] of [["character.bin", data], ["motion.json", motion]]) {
      const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
      const hex = Array.from(hash, x => x.toString(16).padStart(2, "0")).join("");
      if (hex !== meta.sha256[filename]) throw Error("Package mismatch: " + filename);
    }
    return new StudioCharacter(meta, data, JSON.parse(new TextDecoder().decode(motion)));
  }

  static async fromURL(base) {
    async function read(file) {
      const response = await fetch(base + "/" + file);
      if (!response.ok) throw Error("Failed to load " + file);
      return response.arrayBuffer();
    }
    const [header, data, motion] = await Promise.all(["character.json","character.bin","motion.json"].map(read));
    return StudioCharacter.load(JSON.parse(new TextDecoder().decode(header)), data, motion);
  }

  constructor(meta, data, clips) {
    this.meta = meta;
    this.clips = clips;
    for (const clip of Object.values(clips)) {
      for (const key of clip.frames) {
        if (Object.hasOwn(key,"face")) StudioCharacter.validateFace(key.face, meta.controls);
      }
    }
    this.arrays = {};
    const types = {f32: Float32Array, u32: Uint32Array, u8: Uint8Array};
    for (const [key, desc] of Object.entries(meta.arrays)) {
      const count = desc.shape.reduce((product, n) => product * n, 1);
      this.arrays[key] = new types[desc.type](data, desc.offset, count);
    }
    if (!StudioCharacter.vector(meta.parents, 55) || meta.parents[0] !== -1 ||
        meta.parents.slice(1).some((parent, i) => !Number.isInteger(parent) || parent < 0 || parent > i))
      throw Error("Invalid hierarchy");
    if (!Array.isArray(meta.joints) || meta.joints.length !== 55 ||
        !meta.joints.every(joint => StudioCharacter.vector(joint, 3))) throw Error("Invalid joints");
  }

  static validateFace(face, controls) {
    if (face === null || typeof face !== "object" || Array.isArray(face))
      throw Error("Expected named expression controls");
    for (const [key, amount] of Object.entries(face)) {
      if (!controls.includes(key) || !Number.isFinite(amount) || amount < 0 || amount > 1)
        throw Error("Invalid expression: " + key);
    }
  }

  pose(action, seconds) {
    const clip = this.clips[action];
    if (typeof action !== "string" || !Object.hasOwn(this.clips, action) || !Number.isFinite(seconds))
      throw Error("Unknown action or invalid time");
    const elapsed = seconds % clip.duration;
    const phase = (elapsed < 0 ? elapsed + clip.duration : elapsed) * clip.fps;
    const index = Math.min(Math.floor(phase), clip.frames.length-2);
    const a = clip.frames[index], b = clip.frames[index+1];
    return StudioCharacter.blend(a, b, phase-index);
  }

  static blend(a, b, weight) {
    const mix = (x, y) => x + (y-x)*weight;
    const vector = (v, w) => v.map((x, i) => mix(x, w[i]));
    let face;
    if (a.face || b.face) {
      const keys = new Set([...Object.keys(a.face ?? {}), ...Object.keys(b.face ?? {})]);
      face = Object.fromEntries([...keys].sort().map(k => [k,mix(a.face?.[k] ?? 0,b.face?.[k] ?? 0)]));
    }
    return {
      ...(face ? {face} : {}),
      rotation: a.rotation.map((r,i) => vector(r,b.rotation[i])),
      translation: vector(a.translation,b.translation),
      ball: a.ball && b.ball ? vector(a.ball,b.ball) : (a.ball || b.ball),
      ballOpacity: mix(a.ballOpacity ?? 0,b.ballOpacity ?? 0)
    };
  }

  static rotation([x,y,z]) {
    const angle = Math.hypot(x,y,z);
    if (!angle) return [1,0,0,0,1,0,0,0,1];
    x /= angle; y /= angle; z /= angle;
    const c = Math.cos(angle), s = Math.sin(angle), u = 1-c;
    return [c+x*x*u, x*y*u-z*s, x*z*u+y*s, y*x*u+z*s, c+y*y*u,
            y*z*u-x*s, z*x*u-y*s, z*y*u+x*s, c+z*z*u];
  }

  transforms(pose) {
    if (!Array.isArray(pose.rotation) || pose.rotation.length !== 55 ||
        !pose.rotation.every(r => StudioCharacter.vector(r, 3)) ||
        !StudioCharacter.vector(pose.translation, 3)) throw Error("Invalid local rig pose");
    const {parents, joints} = this.meta;
    const world = [], rotation = [];
    const matrices = new Float32Array(55*12);
    for (let i=0; i<55; i++) {
      const local = StudioCharacter.rotation(pose.rotation[i]);
      const parent = parents[i], pivot = joints[i], base = i*12;
      const global = [];
      world[i] = [];
      for (let row=0; row<3; row++) {
        const k = 3*row;
        let center = pivot[row] + pose.translation[row];
        if (i) {
          const upper = rotation[parent];
          center = world[parent][row];
          for (let col=0; col<3; col++) {
            center += upper[k+col]*(pivot[col]-joints[parent][col]);
            global[k+col] = upper[k]*local[col] + upper[k+1]*local[3+col] + upper[k+2]*local[6+col];
          }
        } else {
          for (let col=0; col<3; col++) global[k+col] = local[k+col];
        }
        world[i][row] = center;
        let shift = center;
        for (let col=0; col<3; col++) {
          matrices[base+4*row+col] = global[k+col];
          shift -= global[k+col]*pivot[col];
        }
        matrices[base+4*row+3] = shift;
      }
      rotation.push(global);
    }
    if (!matrices.every(Number.isFinite)) throw Error("Invalid rig transform");
    return {matrices, joints:world};
  }

  sample(action="idle", seconds=0, face=null, options={}) {
    if (options.pose != null && options.matrices != null) throw Error("Supply pose or matrices, not both");
    const lod = options.lod ?? "full";
    if (typeof lod !== "string" || !Object.hasOwn(this.meta.levels, lod))
      throw Error("Invalid level of detail");
    const count = this.meta.levels[lod];
    let pose = null, frame;
    if (options.matrices != null) {
      if (!StudioCharacter.vector(options.matrices, 660))
        throw Error("Expected 55 finite row-major 3×4 skin transforms");
      frame = {matrices: new Float32Array(options.matrices)};
      if (!frame.matrices.every(Number.isFinite)) throw Error("Skin transforms overflow float32");
      frame.joints = this.meta.joints.map(([x,y,z],i) => [0,1,2].map(row => {
        const off = 12*i + 4*row, m = frame.matrices;
        return m[off]*x+m[off+1]*y+m[off+2]*z+m[off+3];
      }));
    } else {
      pose = options.pose ?? this.pose(action, seconds);
      frame = this.transforms(pose);
    }
    const fields = this.arrays;
    if (face === null) face = pose && Object.hasOwn(pose,"face") ? pose.face : {};
    StudioCharacter.validateFace(face, this.meta.controls);
    // Rest arrays are immutable. Only allocate scratch data for active expression channels.
    const keys = Object.keys(face).sort();
    const xyz = keys.length ? fields.xyz.slice() : fields.xyz;
    const rgb = keys.length ? fields.rgb.slice() : fields.rgb;
    for (const key of keys) {
      const amount = face[key];
      const ids = fields[key+".ids"], dx = fields[key+".xyz"], color = fields[key+".rgb"];
      if (amount === 0) continue;
      for (let i=0; i<ids.length; i++) {
        const offset = ids[i]*3;
        for (let axis=0; axis<3; axis++) {
          xyz[offset+axis] += dx[i*3+axis]*amount;
          rgb[offset+axis] += color[i*3+axis]*amount;
        }
      }
    }
    return {...frame, fields, xyz, rgb, count, pose};
  }

  // Evaluate one bound point for contact probes, rig debugging and cross-runtime checks.
  static point(frame, id) {
    if (!Number.isInteger(id) || id<0 || id>=frame.fields.order.length) throw Error("Invalid point ID");
    const result = [0,0,0], m = frame.matrices, xyz = frame.xyz, p = id*3;
    const slots = frame.fields.bones.length / frame.fields.order.length;
    for (let j=slots*id; j<slots*(id+1); j++) {
      for (let row=0; row<3; row++) {
        const k = frame.fields.bones[j]*12 + row*4;
        result[row] += frame.fields.weights[j]*(m[k]*xyz[p]+m[k+1]*xyz[p+1]+m[k+2]*xyz[p+2]+m[k+3]);
      }
    }
    return result;
  }
}
if (typeof module !== "undefined") module.exports = StudioCharacter;
if (typeof window !== "undefined") window.StudioCharacter = StudioCharacter;
