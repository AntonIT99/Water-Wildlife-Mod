# Brief for the modelling agent

Copy the text below into the agent's prompt, fill in what is in `<…>` and delete what does not apply. The
agent knows nothing else. The bracketed notes are for you. For several species at once, [batches.md](batches.md)
says how to split it into a common file and a short prompt for each.

---

Create the 3D model, texture and animations of a `<common name>` (`<Latin name>`) for a Minecraft mod. The
user studies fish and will notice anatomical mistakes. The European perch is approved and is the quality
bar.

PROJECT: `<absolute path>`. Read docs/models.md, AGENTS.md and tools/species/:
european_perch.py is the approved example `<and name the existing species closest in shape>`, the other
modules are shared helpers. Model this species from its own proportions; it must not be a recoloured perch.

YOU OWN ONLY THESE FILES. Others are being edited at the same time, so touch nothing else, run no Gradle,
start no game, make no commits:
- tools/species/`<name>`.py, which reproducibly generates the three assets:
- common/src/main/resources/assets/waterwildlife/geo/entity/`<name>`.geo.json
- common/src/main/resources/assets/waterwildlife/animations/entity/`<name>`.animation.json
- common/src/main/resources/assets/waterwildlife/textures/entity/`<name>`.png

You may add general helpers to the shared modules if the existing species' scripts still write exactly the
same files: compare checksums of their assets before and after running them. `<Not while another agent uses
the modules.>` Previews go to
`<scratch>`. Python 3 with numpy and Pillow is available; install nothing.

REFERENCES: photos in `<folder>`, NN.jpg, with sheet.png as numbered contact sheet. `<Which photo to
measure from (a flat side view), which show the head, the spread fins, the front, the back from above, the
living colours, a shoal.>` They are references for shape, colour and pattern: paint the texture yourself,
do not paste or project photo pixels, because most licences are share-alike.

What I see in them, to be checked by you: `<outline and highest point; head, mouth, eye size and colour;
each fin with shape, colour and ray counts; ground colours of back, flank and belly; the marks the species
is known by; lines, scales, bars; what the text sources get wrong.>`

SIZE: an adult of exactly `<model length>` cm total length, snout to tip of the caudal fin, at real size: 16
units = 1 block = 1 m, so `<length × 0.16>` units. Head towards -Z, lowest point of the belly near y = 0.2
(fish under 6 cm: 0.03, or they float above their own hitbox; with long fins below: fin tips at 0),
x = 0 the plane of symmetry, middle of the length at z = 0. The game scales it for fish of `<min>` to `<max>`
cm.

STYLE: a believable, detailed animal that still belongs in Minecraft: faceted low-poly, one normal per
face, crisp deliberate pixels, form painted softly into the texture without light from one side. The user's
complaint about the first perch was that it looked 2D. So give the cross-section a real curve with clearly
different normals on upper back, upper flank, middle, lower flank and belly, real width by the references
(`<about … % of body height>`), and relief on the head: cheek, gill cover edge with crease, eye socket, jaw.
Paired fins stand off the body. `<What is hard about this species, for example silver that must not turn
into dull grey.>`

LIMITS:
- At most about `<number for this length, from the table in SKILL.md>` faces. Spend them on the rounded cross-section, the
  head and the outline of the fins; gill cover, lips, fin rays and small relief can be painted.
- Texture at most 512x256 `<512x512 for an animal over 1 m>`, its size stated in the geo description. No mipmaps in
  the game, so keep contrast between single pixels low and put strong contrast into larger shapes.
- Every face has 3 or 4 corners. GeckoLib rejects a model with a single face of 5, and the game stops when it draws it;
  meshkit.py reports such a face.
- The version seen from afar comes from `Model.add_far` in meshkit.py, called at the end of build() as in the
  other scripts: about `<number from the same table>` faces. Look at it with preview.py --far, beside the full one; at 60 pixels
  they must look alike.
- Alpha is cutout, 0 or 255, except for a species registered with `clearSkin` in `WildlifeClient`, as the barreleye is for its head. Fins are single flat sheets visible from both sides.
- No gaps where fins meet the body, nor between bones bent by up to 20 degrees. No stretched texels on back
  and belly. A mesh moves rigidly with its bone.

BONES: root > body (front part with head) > rear > tail > caudal_fin; dorsal_fin_1, pectoral_left,
pectoral_right, pelvic_left, pelvic_right and jaw under body; dorsal_fin_2 and anal_fin under rear. `<Fins it
lacks or has more of. A single long dorsal fin is split into both dorsal bones and must look like one; a
single short one far back is dorsal_fin_2, without dorsal_fin_1.>`

ANIMATIONS, seamless loops, named animation.`<name>`.idle / swim / dart / flop:
- idle: hovering, 2-3 s, sculling pectorals.
- swim: `<cruising speed>` body lengths per second, a travelling wave growing towards the tail, about 2 beats per
  second. `<How this species swims: stiff front, whole body like an eel, …>`
- dart: fleeing, about 6 beats per second, larger amplitude, dorsal fin folded, pectorals pressed to the body.
- flop: out of water, on its side (root rolled 90 degrees about Z), beating hard.
- `<Only for hunters and fish that breathe air:>` gape: the pose with the mouth open, held with the bone `jaw`, as
  `tools/species/arapaima.py` does. The game looks for it by that name.
`<Slower beats for a large animal.>`

HOW TO WORK: render the real exported files with preview.py: side, front, top, below, three-quarter views
and animation poses, and the side view also at about 250 and 60 pixels, as players see it. It
lights the fish as the game does; a flank facing east or west gets the least light, so judge that one too. Put your render beside the side photo at the same scale,
criticise it as a fish expert would, and iterate until it is truly good. Expect
several rounds. Keep each script run short.

DONE MEANS: the files exist, the generator reproduces them, the limits are kept, the other species are
unchanged, and you have looked at the final previews from every angle and in every animation. Report
briefly: face count (full and far), texture size, the paths of your 3-5 best previews, and honestly what is still
weak. Give as shares of the length: greatest body width, body height without fins, and the height at which the jaws
meet above y = 0 (not above the belly: with long fins below it the two differ).
