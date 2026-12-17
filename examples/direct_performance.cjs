// Node 22+ example. Animation and rendering do not require the LHM++ checkpoint.
const fs = require("node:fs");
const path = require("node:path");
const StudioCharacter = require("../performance/web/runtime.js");

async function direct(folder) {
  function bytes(name) {
    return Uint8Array.from(fs.readFileSync(path.join(folder, name))).buffer;
  }
  const meta = JSON.parse(new TextDecoder().decode(bytes("character.json")));
  const actor = await StudioCharacter.load(meta, bytes("character.bin"), bytes("motion.json"));
  const dialogue = t => actor.sample("explain", t, {jawOpen:.56, mouthInterior:.9, browInnerUp:.7});
  const first = dialogue(1.3);
  const kick = actor.sample("kick", 53/30, {browDownLeft:.6, browDownRight:.6});
  const replay = actor.sample("", 0, {}, {matrices:kick.matrices});
  const probe = f => StudioCharacter.point(f, 0);
  if (String(probe(first))!==String(probe(dialogue(1.3)))) throw Error("Rewind failed");
  if (String(replay.joints[7])!==String(kick.joints[7]) &&
      Math.hypot(...replay.joints[7].map((x,i)=>x-kick.joints[7][i]))>1e-5) throw Error("Invalid external pose");
  console.log(JSON.stringify({character_id:meta.character_id, points:first.count,
    dialogue_point_0:probe(first), kick_point_0:probe(kick), rewind_point_0_identical:true}));
}
direct(process.argv[2]).catch(error=>{console.error(error);process.exitCode=1;});
