"use strict";

const byId = id => document.getElementById(id);
function decode(packageData,name) {
  const str = atob(packageData[name]);
  const bytes = new Uint8Array(str.length);
  for (let i=0; i<str.length; i++) bytes[i] = str.charCodeAt(i);
  delete packageData[name];
  return bytes.buffer;
}
function choose(selector, button) {
  for (const b of document.querySelectorAll(selector)) {
    b.classList.toggle("selected", b===button);
    b.setAttribute("aria-pressed", String(b===button));
  }
}

async function direct() {
  async function load(data) {
    const meta=JSON.parse(new TextDecoder().decode(decode(data,"character.json")));
    return StudioCharacter.load(meta,decode(data,"character.bin"),decode(data,"motion.json"));
  }
  const character=await load(embeddedCharacter[0]), meta=character.meta;
  const partner=embeddedCharacter[1] ? await load(embeddedCharacter[1]) : character;
  byId("partner").checked=partner!==character;
  if (partner!==character) byId("partner").parentElement.firstChild.textContent=partner.meta.credit.name;
  const floorY=subject=>Math.min(subject.joints[10][1],subject.joints[11][1])-.039;
  const canvas = byId("actor"), ground = byId("ground"), marks = byId("marks");
  const renderer = new StudioRenderer(canvas);
  window.studioStage = {character, partner, renderer};
  const dials = {}, presets = {
    neutral:{}, warm:{Smile:75, Cheeks:30, Brows:14},
    intent:{Brows:-65, Tension:70, Blink:8}, surprise:{Jaw:70,Brows:88,Cheeks:8}
  };
  let action=initialAction, view="body", time=action==="wave"?1.22:0, playing=true, dirty=true, previous=null;
  let yaw=-.23, pitch=.06, zoom=1, drag=null;
  let last=performance.now(), before=last, frames=0, lastPose=null;
  const threshold = renderer.gl ? 1000/60 : 1000/24;
  const footY=floorY(meta);
  const height = meta.joints[15][1]+.185-footY;
  let track=null, sound=null, trackTime=0, loading=0;
  const picker=byId("import"), status=byId("trackStatus");
  function clearTrack() {
    if (sound) {
      sound.pause();
      URL.revokeObjectURL(sound.src);
    }
    track=null; sound=null; trackTime=0; dirty=true;
    status.textContent="Manual controls only";
    byId("performance").textContent="Load performance";
    byId("performance").classList.remove("active");
  }
  byId("performance").onclick=()=>picker.showModal();
  byId("done").onclick=()=>picker.close();
  byId("detach").onclick=()=>{loading++;clearTrack();byId("local").value="";};
  byId("local").onchange=async e=>{
    const files=Array.from(e.target.files);
    if (!files.length) return;
    const token=++loading;
    play(false);
    clearTrack();
    try {
      const json=files.find(f=>/\.json$/i.test(f.name));
      const wav=files.find(f=>/\.wav$/i.test(f.name));
      if (files.length!==Number(!!json)+Number(!!wav)) throw Error("Choose one JSON and/or one WAV file");
      status.textContent="Reading locally…";
      const next=json ? new StudioFaceTrack(JSON.parse(await json.text()),meta.controls)
                     : await StudioFaceTrack.envelope(wav,meta.controls);
      if (token!==loading) return;
      if (wav) {
        sound=new Audio(URL.createObjectURL(wav));
        sound.loop=true;
        sound.onplay=()=>{if(!playing && sound) sound.pause();};
      }
      track=next;
      preset("neutral");
      status.textContent=files.map(f=>f.name).join(" + ")+" · "+track.duration.toFixed(2)+" s. Track keys override matching dials. Press Play to begin.";
      byId("performance").textContent=json ? "Face track loaded" : "Voice preview";
      byId("performance").classList.add("active");
    } catch(error) { if (token===loading) status.textContent=error.message; }
  };
  byId("name").textContent=meta.credit.name;
  for (const key of Object.keys(character.clips)) {
    if (["idle","wave","explain","kick"].includes(key)) continue;
    const b=document.createElement("button");
    b.dataset.clip=key; b.textContent=key;
    document.querySelector(".actions").appendChild(b);
  }
  for (const {meta} of new Set([character,partner])) {
  for (const line of [meta.credit.name,meta.credit.attribution,meta.credit.modifications || "Animated locally.",meta.credit.terms,
                      ...(meta.motion_sources || []).map(s=>s.credit),
                      ...(meta.source.layers || []).map(s=>s.attribution || "Check layer terms before reuse."),
                      "Character " + meta.character_id.slice(0,16) + " · " + meta.controls.length + " controls"]) {
    const element=document.createElement("p");
    element.textContent=line;
    byId("attribution").appendChild(element);
  }
  }
  byId("credit").onclick=()=>byId("rights").showModal();
  byId("close").onclick=()=>byId("rights").close();
  for (const name of ["Smile","Jaw","Brows","Blink","Gaze X","Gaze Y","Cheeks","Tension"]) {
    const label=document.createElement("label"), slider=document.createElement("input");
    const value=document.createElement("output");
    label.append(name,slider,value);
    slider.type="range";
    slider.min=["Brows","Gaze X","Gaze Y","Smile"].includes(name) ? -100 : 0;
    slider.max=100;
    slider.setAttribute("aria-label",name);
    slider.oninput=()=>{
      value.value=slider.value;
      choose("[data-face]",null);
      dirty=true;
    };
    dials[name]=slider;
    byId("dials").appendChild(label);
  }
  function preset(name) {
    for (const [key, slider] of Object.entries(dials)) {
      slider.value=presets[name][key] || 0;
      slider.nextElementSibling.value=slider.value;
    }
    choose("[data-face]", document.querySelector('[data-face="'+name+'"]'));
    dirty=true;
  }
  let rise=0;
  function selectAction(button, initial=false) {
    const keys=character.clips[action].frames;
    const recorded=keys.some(f=>Object.hasOwn(f,"face"));
    // A fixed take-wide framing leaves room above the head on jumps.
    rise=recorded ? keys.reduce((high,f)=>Math.max(high,f.translation[1]),0) : 0;
    byId("recording").style.display=recorded?"flex":"none";
    byId("take").textContent=button.textContent;
    choose("[data-clip]",button);
    if (recorded) {
      preset("neutral");
      if (initial) byId("light").value="1";
    }
  }
  preset(action==="wave"?"warm":"neutral");
  selectAction([...document.querySelectorAll("[data-clip]")].find(b=>b.dataset.clip===action),true);
  function expression(pose) {
    const read=k=>Number(dials[k].value)/100;
    const out={jawOpen:read("Jaw"), mouthInterior:Math.min(1,3*read("Jaw")),
               browInnerUp:Math.max(0,read("Brows")),faceTension:read("Tension")};
    for (const side of ["Left","Right"]) {
      const sideways=(side==="Left"?1:-1)*read("Gaze X");
      const weights={mouthSmile:read("Smile"),mouthFrown:-read("Smile"),browDown:-read("Brows"),
        browOuterUp:read("Brows"),eyeBlink:read("Blink"),cheekSquint:read("Cheeks"),
        eyeLookOut:sideways,eyeLookIn:-sideways,eyeLookUp:read("Gaze Y"),eyeLookDown:-read("Gaze Y")};
      for (const [key,value] of Object.entries(weights)) if (value>0) out[key+side]=value;
    }
    if (track) return {...out,...track.sample(sound ? sound.currentTime : trackTime)};
    return byId("followFace").checked ? {...out,...pose.face} : out;
  }
  function play(on) {
    playing=on;
    if (sound) {
      sound.playbackRate=Number(byId("speed").value);
      if (!on) sound.pause();
      else sound.play().catch(error=>{status.textContent=error.message;play(false);picker.showModal();});
    }
    byId("play").classList.toggle("paused",!on);
    byId("play").setAttribute("aria-label",on?"Pause":"Play");
    last=performance.now();
    dirty=true;
  }
  byId("speed").onchange=()=>{if (sound) sound.playbackRate=Number(byId("speed").value);};
  byId("play").onclick=()=>play(!playing);
  byId("time").oninput=()=>{
    play(false);
    previous=null;
    if (track) {
      trackTime=Number(byId("time").value)*track.duration;
      if (sound && Number.isFinite(sound.duration)) sound.currentTime=Number(byId("time").value)*sound.duration;
    }
    time=Number(byId("time").value)*(character.clips[action].duration-1e-6);
  };
  for (const b of document.querySelectorAll("[data-clip]")) b.onclick=()=>{
    previous=playing && lastPose ? {pose:lastPose,start:performance.now()} : null;
    action=b.dataset.clip;
    time=playing?0:character.clips[action].duration*(action==="kick"?.53:.44);
    selectAction(b);
    dirty=true;
  };
  for (const b of document.querySelectorAll("[data-face]")) b.onclick=()=>preset(b.dataset.face);
  byId("clear").onclick=()=>preset("neutral");
  for (const b of document.querySelectorAll("[data-view]")) b.onclick=()=>{
    view=b.dataset.view;
    choose("[data-view]",b);
    zoom=1; pitch=view==="body"?.06:0;
    dirty=true;
  };
  for (const id of ["lod","skeleton","light","partner","followFace"]) byId(id).onchange=()=>{dirty=true;};
  byId("resetView").onclick=()=>{yaw=0; pitch=0; zoom=1; dirty=true;};
  canvas.onpointerdown=e=>{
    canvas.setPointerCapture(e.pointerId);
    drag={x:e.clientX,y:e.clientY,yaw,pitch};
  };
  canvas.onpointermove=e=>{
    if (!drag) return;
    yaw=drag.yaw-(e.clientX-drag.x)*.009;
    pitch=Math.max(-1.2,Math.min(1.2,drag.pitch+(e.clientY-drag.y)*.006));
    dirty=true;
  };
  canvas.onlostpointercapture=()=>{drag=null;};
  canvas.onwheel=e=>{
    e.preventDefault();
    zoom=Math.max(.48,Math.min(5,zoom*Math.exp(-e.deltaY*.001)));
    dirty=true;
  };
  document.addEventListener("keydown",e=>{
    if (e.code==="Space" && e.target===document.body) {e.preventDefault();play(!playing);}
  });
  new ResizeObserver(()=>{dirty=true;}).observe(canvas);
  function render(now) {
    const dpr=Math.min(renderer.gl?1.5:1,devicePixelRatio);
    const w=Math.max(1,Math.round(canvas.clientWidth*dpr)), h=Math.max(1,Math.round(canvas.clientHeight*dpr));
    for (const target of [canvas,ground,marks]) {
      if (target.width!==w || target.height!==h) {target.width=w;target.height=h;}
    }
    let pose=character.pose(action,time);
    if (previous) {
      const blend=Math.max(0,Math.min(1,(now-previous.start)/320));
      pose=StudioCharacter.blend(previous.pose,pose,blend*blend*(3-2*blend));
      if (blend>=1) previous=null;
    }
    lastPose=pose;
    const lod=byId("lod").value;
    const actor=character.sample(action,time,expression(pose),{pose,lod});
    const cast=[actor];
    if (byId("partner").checked) {
      const second=partner.sample("explain",time+.4,{browInnerUp:.3,mouthSmileLeft:.2,mouthSmileRight:.2}, {lod});
      second.offset=[.72,footY-floorY(partner.meta),-.30];
      cast.push(second);
    }
    const head=actor.joints[15], body=view==="body";
    const target=body?[cast.length===2?.34:0,footY+(height+rise)*.5,0]:[head[0],head[1]-(view==="face"?-.012:.18),head[2]+.034];
    const span=body?(height+rise)*1.19:view==="face"?.40:.92;
    const scale=zoom*Math.min(h/span,w/(body?(cast.length===2?2.12:1.52):span*.91));
    const camera={yaw,pitch,target,scale,exposure:Number(byId("light").value)};
    const project=([x,y,z])=>{
      x-=target[0]; y-=target[1]; z-=target[2];
      const side=x*Math.cos(yaw)-z*Math.sin(yaw), forward=x*Math.sin(yaw)+z*Math.cos(yaw);
      return [w/2+scale*side,h/2+scale*(Math.sin(pitch)*forward-y*Math.cos(pitch))];
    };
    const floor=ground.getContext("2d"), overlay=marks.getContext("2d");
    floor.clearRect(0,0,w,h);overlay.clearRect(0,0,w,h);
    if (body) {
      for (const f of cast) {
        const [x,y]=project([f.offset?.[0]||0,footY,f.offset?.[2]||0]);
        floor.save();
        floor.translate(x,y);floor.scale(scale,scale*.17);
        const gradient=floor.createRadialGradient(0,0,.02,0,0,.51);
        gradient.addColorStop(0,"#192a3160");gradient.addColorStop(1,"#192a3100");
        floor.fillStyle=gradient;floor.fillRect(-.52,-.52,1.04,1.04);floor.restore();
      }
    }
    if (pose.ball && pose.ballOpacity>0) {
      const ctx=Math.cos(yaw)*Math.cos(pitch)>0?overlay:floor;
      const [x,y]=project(pose.ball), r=.11*scale;
      ctx.save();ctx.globalAlpha=pose.ballOpacity;
      const grad=ctx.createRadialGradient(x-r*.33,y-r*.41,0,x,y,r);
      grad.addColorStop(0,"white");grad.addColorStop(.74,"#e6e9df");grad.addColorStop(1,"#919d9c");
      ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);ctx.fillStyle=grad;ctx.fill();ctx.clip();
      ctx.fillStyle="#263440";
      for (let j=-1;j<5;j++) {
        const a=j*2*Math.PI/5+(pose.ball[2]*6);
        const cx=x+(j<0?0:.9*r*Math.cos(a)),cy=y+(j<0?0:.9*r*Math.sin(a));
        ctx.beginPath();
        for(let k=0;k<5;k++)ctx.lineTo(cx+.35*r*Math.cos(a+k*2*Math.PI/5),cy+.35*r*Math.sin(a+k*2*Math.PI/5));
        ctx.closePath();ctx.fill();
      }
      ctx.restore();
    }
    renderer.render(cast,camera);
    if (byId("skeleton").checked) {
      overlay.strokeStyle="#8efad4";overlay.lineWidth=2*dpr;overlay.fillStyle="#163940";
      for (let id=1;id<25;id++) {
        const p=project(actor.joints[id]), q=project(actor.joints[meta.parents[id]]);
        overlay.beginPath();overlay.moveTo(...q);overlay.lineTo(...p);overlay.stroke();
        overlay.beginPath();overlay.arc(...p,3.3*dpr,0,2*Math.PI);overlay.fill();overlay.stroke();
      }
    }
    byId("time").value=time/character.clips[action].duration;
    byId("clock").textContent=time.toFixed(2)+" s";
    frames++;
    if (now-before>750 || !playing || !byId("stats").textContent) {
      const speed=playing && frames>1?Math.round(frames*1000/(now-before))+" fps":playing?"Live":"Paused";
      byId("stats").textContent=(actor.count*cast.length/1000)+"k splats · "+speed;
      before=now; frames=0;
    }
  }
  function tick(now) {
    if (dirty || (playing && now-last>=threshold) || previous) {
      if (playing) {
        const dt=Math.max(0,now-last)*.001*Number(byId("speed").value);
        time=(time+dt)%character.clips[action].duration;
        if (track && !sound) trackTime=(trackTime+dt)%track.duration;
      }
      last=now;
      render(now);
      dirty=false;
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

direct().catch(error=>{
  byId("error").hidden=false;
  byId("error").textContent="Could not open this character. "+error.message;
  console.error(error);
});
