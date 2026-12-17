"use strict";

// Track times in seconds. A missing channel at a key means zero.
class StudioFaceTrack {
  constructor(keys, controls) {
    let last = -1;
    if (!Array.isArray(keys) || keys.length<2) throw Error("Supply at least two face keys");
    for (const {time,face} of keys) {
      if (!Number.isFinite(time) || time < 0 || time<=last || !face || typeof face!=="object" || Array.isArray(face))
        throw Error("Use increasing, nonnegative face times");
      for (const [name,value] of Object.entries(face)) {
        if (!controls.includes(name) || !Number.isFinite(value) || value<0 || value>1)
          throw Error("Invalid face control: "+name);
      }
      last=time;
    }
    this.keys = keys;
    this.duration = last;
  }
  sample(time) {
    if (!Number.isFinite(time)) throw Error("Invalid face time");
    const keys = this.keys;
    if (time<=keys[0].time) return {...keys[0].face};
    if (time>=this.duration) return {...keys.at(-1).face};
    let lo=0, hi=keys.length-1;
    while (hi-lo>1) {
      const mid=(lo+hi)>>1;
      if (keys[mid].time>time) hi=mid; else lo=mid;
    }
    const a=keys[lo], b=keys[hi], w=(time-a.time)/(b.time-a.time);
    const face={};
    for (const name of Object.keys({...a.face,...b.face}))
      face[name]=(a.face[name]||0)*(1-w)+(b.face[name]||0)*w;
    return face;
  }
  // Audio-only timing preview. Use authored visemes or measured controls for dialogue.
  static async envelope(file,controls) {
    const ctx = new AudioContext();
    try {
      const clip = await ctx.decodeAudioData(await file.arrayBuffer());
      const levels=[], rate=clip.sampleRate, x=clip.getChannelData(0);
      for(let frame=0;frame<clip.duration*30;frame++) {
        const start=Math.round(frame*rate/30), end=Math.min(x.length,start+Math.round(rate/30));
        let energy=0;
        for(let i=start;i<end;i++) energy+=x[i]*x[i];
        levels.push(Math.sqrt(energy/Math.max(1,end-start)));
      }
      const reference=Math.max(.025,[...levels].sort((a,b)=>a-b)[Math.floor(.95*levels.length)]);
      const keys=levels.map((level,i)=>{
        const drive=Math.max(0,Math.min(1,(level-.003)/reference));
        return {time:i/30,face:{jawOpen:.66*drive,mouthInterior:drive}};
      });
      keys.push({time:clip.duration,face:{jawOpen:0,mouthInterior:0}});
      return new StudioFaceTrack(keys,controls);
    } finally {await ctx.close();}
  }
}
if (typeof module!=="undefined") module.exports=StudioFaceTrack;
if (typeof window!=="undefined") window.StudioFaceTrack=StudioFaceTrack;
