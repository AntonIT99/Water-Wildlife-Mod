---
name: add-species
description: Adds a real aquatic species to the Water Wildlife mod, from research and reference photos through model, texture, animations, habitat, code, names, field guide and tests to pictures from the running game. Use this skill whenever a new fish or other water animal should be added, tried out or planned ("let's do a pike", "add roach next", a bare Wikipedia link to a species), and also when an existing species gets a new model, other facts or another habitat; then follow only the steps concerned.
---

# Add a species

The goal is an animal someone who studies fish recognises at once, living where it really lives. Read
`AGENTS.md` for the rules and `docs/models.md`, `docs/species.md`, `docs/behaviour.md` and `docs/spawning.md` for how
things work; this file is the order of work and what experience added to it.

Unless the user asked for several, make one species, show it and wait: feedback on it improves the next.
For several, read [references/batches.md](references/batches.md) too: agents model them side by side, nothing
starts the game until all are built, and one client then checks them all.

Scripts are in `scripts/` beside this file, need Python 3 (`references.py` also Pillow) and explain
themselves with `--help`. Put photos, previews and screenshots in a scratch folder, never in the
repository: most photo licences are share-alike.

## Where to work

Look who else is at work, before anything else:

```
python .claude/skills/add-species/scripts/sessions.py list
git status && git fetch && git worktree list
```

**Alone: work on `master` directly, in the main checkout.** No branch and no worktree are needed if nobody is listed,
`git status` is clean or the changes are yours, there is no worktree of another session, and `git pull --ff-only` brings
`master` up to date. Join all the same (below), so that a session that starts later sees you. If one lands while you
work, the main checkout may be on a branch `unfinished-…` afterwards: your files are as they were, and `land.py` brings
them to `master` once you have committed.

**Not alone: take a worktree with its own branch**, so that nobody's unfinished files get in the way of another. Changes there that you did not make belong to somebody, so leave them alone.
If you were given another branch, by the user or by the session's own instructions as cloud sessions often are, stay on it.

```
git worktree add <scratch>/wt -b <branch> master
cd <scratch>/wt
python .claude/skills/add-species/scripts/sessions.py join --about "European fresh water" --species tench,zander --shared "fish that rest at night"
```

`join` refuses a species that another session has, and gives this checkout a port of its own, which the other scripts
then use by themselves. [references/batches.md](references/batches.md) says how to land on `master` again.
Agents that only model are no reason for a branch: they own separate files and never commit.
Commit to `master` only what is finished, so that it always builds. Push only if the user has asked for it.

**Never run `gradlew --stop`:** it ends the builds and tests of every session, which then look as if they had failed.

## 1. Collect facts and photos

```
python .claude/skills/add-species/scripts/references.py "Oblada melanura" <scratch>/oblada-ref
```

It fetches the Wikipedia text, its German and French titles (often only the Latin name; the common one is
then in the article), FishBase's key facts, and photos with numbered contact sheets: `sheet.png` from Wikimedia Commons and
`sheet_inaturalist.png` from iNaturalist (`iNN.jpg`), which often has wild fish photographed flat from the side. Look at
the sheets, then at the best photos one by one. You need at least one exact side view; if there
is none, raise `--most`; if the category of the species itself has few photos, search Commons for its Latin and common
names, because many are filed elsewhere. Some observations on iNaturalist show a hybrid or a pet form.

Search the web for what is still missing. The code needs:

| Fact | Used for |
| --- | --- |
| Common, smallest and largest length (the spread of sizes follows from them; for the largest take the greatest documented length, never one calculated or unconfirmed: give the usual largest as `maxLength` and the published one with `.withGiants(…)`, so that giants stay rare; if its weight then comes out above the greatest on record, `.withHeaviest(…)`); length-weight `a` and `b` for **total length in cm** | `FishBiology`: size, health |
| Cruising and fleeing speed in body lengths per second | movement, choice of animation |
| Greatest body width as a share of the length, from a photo from above or the front; correct it from the finished model | `bodyWidth`: what can be hit |
| Height at which the jaws meet, as a share of the length, from the finished model | `mouthHeight`: how it reaches bait and prey |
| Whether male and female, or young and old, look different, and from what length | `maleLength`, with a texture `<name>_male.png`: a must where the difference is clear; all others get `ONE_COLOUR`. The usual length has to be below `maleLength`, for the guide draws it as the female. Are the males the smaller ones, as in the lumpfish: `.withSmallMales()` |
| Whether the young have quite other colours, and until what length | `.withYoungColours(until, shortest, oneIn)`, with a texture `<name>_young.png`; see `docs/models.md` |
| Whether a few wild ones have quite another colour, and how rarely | `.withVariant("<colour>", oneIn)`, with a texture `<name>_<colour>.png` and a spawn egg of its own; see `docs/models.md` |
| Swims about, never stops because it breathes by swimming (`ROVING`, for large sharks), hangs in wait, lies on the bottom, creeps over it, walks on it, lives in a burrow, or stays at one home such as an anemone | `SwimStyle` |
| Published depth range and main food | `FieldNotes`, told by the field guide. A hunter with `solitaryLength` often has room for two foods only; `pages.py` tells |
| What it spawns on (plants, soft bottom, rock or other hard things, open water) and at what age it is mature: FishBase's "Reproduction" page and its `tm` | `Broods`, told by the field guide if published ; of one that bears live young, use `guessed` with `OPEN_WATER`, or the guide says that it spawns there |
| Alone or in shoals, how many, from what length alone | `solitaryLength`, `maxShoal`, group sizes. The largest group of a shoaling small fish equals its `maxShoal`: 60 if it is known for enormous schools, 30 to 40 for other large ones; most turn out much smaller (`docs/spawning.md`, Shoals). Always in shoals: `NEVER_SOLITARY`. Always alone: `solitaryLength` 0, `maxShoal` 1, groups of 1 |
| Active by day, by night, at dusk and dawn only (`TWILIGHT`, if sources say that it rests by day and by night) or always: a species rests on the bottom in between and bites less then; near the bottom or in open water | `Activity`, `SwimLevel` |
| Whether it bites people who hurt or corner it, and whether it warns them; only with a source | `withDefence` |
| For fish-eaters: size of prey against their own length, daily ration in % of body weight, how they strike | `Hunting`; all others get null |
| Whether it stuns its prey, shoots insects off plants, cleans other fish or holds on to them | `.withStun(Stun.shock(…))`, `Stun.tail(…)`, `Stun.saw(…)` or `Stun.claw(…)`, `.withSpit(range)`, `.withCleaning()`, `.withCling(Cling.ride(…))` or `Cling.feed(…)`; see `docs/behaviour.md` |
| River, still water, swamp, coast, open or deep sea, cave; depth; climate | `Habitat` |
| Native range: continents, or sides of the oceans; without places people brought it to | `Habitat.nativeTo` |
| What it eats and what eats it | `Guild`: `PREDATOR` if adults live mainly on fish, `BOTTOM_DWELLER` if it lives on or in the ground, `GIANT` from about 5 m on, `SHARK` for large sharks below that, which are few and come on top of the others, `LARGE_FISH` for other fish that mostly exceed about 40 cm and for hunters that shoal in open water, which would fill the five places of the predators, else `SMALL_FISH` |
| What tells it from similar species, and one thing worth knowing about it | its text in the field guide |

Sources contradict each other. For looks, trust photos over text: Wikipedia gives the saddled seabream
small eyes, every photo shows large ones. For behaviour, look for a second source: that search showed that
the seabream is active at night, when our fish would have rested on the bottom. Write down what is
published and what is your estimate; the comment in `Species` and the report to the user both say so.

Before going on, settle the lengths, the length the model is built at (a round number near a typical adult)
and the id. The id is the full English name in lower case, such as `northern_pike`. It can never change
later, because worlds store it.

## 2. Start the model

Delegate it as `AGENTS.md` says, with the brief in [references/model-brief.md](references/model-brief.md).
Fill in every placeholder from what **you saw** in the photos, and name the best photos by number. Do this
before the code, because the agent takes the longest and both can go on side by side.

**Faces follow the length.** The user wants the number of polygons balanced: a very small fish is only a few pixels
large and comes in numbers, so many faces are wasted on it. The quality should still be consistent across species.
Our guide for the brief:

| Model length | Faces at most | Seen from afar |
| --- | --- | --- |
| up to 10 cm | 200 | 70–100 |
| up to 20 cm | 280 | 90–120 |
| up to 50 cm | 360 | 110–150 |
| longer, or with large unusual fins | 600 | 110–150 |
| from 5 m | 900 | 150–200 |

The version seen from afar needs less than half the faces of the other, also in a very simple animal (`FarVersionTest`).

Save on what the texture can carry: gill cover, lips, fin rays, small relief. Do not save on the rounded cross-section,
the head or the outline of the fins, or the fish looks flat. Species made before this rule stay as they are.

The brief assumes the body plan of a typical fish. A flatfish lying on its side is
`.withBody(BodyPlan.FLATFISH)`. An animal built like none so far needs other
bones and movements, and `WildFish` needs a look too. Settle that first, and tell the user if it makes the
species a larger piece of work. `BodyPlan` holds what differs, and the octopus is the example: sounds, ink, the room it
takes up for its length, its meat, and in `tools/items.py` that it is no fish and which colours its drawn icon has. Its brief names the bones and says how
each movement goes.

A ray is `.withBody(BodyPlan.RAY)`, and all its lengths are widths of the disc, W, also in the length-weight relationship. `southern_stingray.py` is the
example, and `RAYS` in `tools/items.py` lists it. The guide relies on where its model lies: snout at z = -0.70 W, tail tip at 1.2 W at most. One with
a longer tail goes into `LONG_TAILS` in `client/guide/Portrait`, as does one with a tusk into `TUSKS`. `idle` lies on the ground, `swim` runs waves along the wings, `flop` stays on the belly. `bodyWidth` is 1. Its sting is `venom`.

A cuttlefish is `.withBody(BodyPlan.CUTTLEFISH)`, and all its lengths are those of the mantle, while the model lies with the middle of its whole length
at z = 0. `common_cuttlefish.py` is the example, and `CUTTLEFISHES` in `tools/items.py` lists it. Beyond the usual movements it needs `jet` (turned round, hind end
ahead), `rest` (on the ground), `buried` (sunk so that y = 0 crosses the mantle at 60 % of its height) and `gape` (arms open, tentacles shot out).

A seahorse is `.withBody(BodyPlan.SEAHORSE)` with `SwimStyle.HOLDING`. Its length runs along the bent body, it stands upright with y = 0 at the lowest point of the tail,
and it never tilts, so `swim` and `dart` lean forward by themselves. `hold` has the tail in a ring round x = 0, z = 0. `long_snouted_seahorse.py` is the
example, and `SEAHORSES` in `tools/items.py` lists it. Its entity type is as high as the standing animal.

A jellyfish, with `base = "WildJellyfish"` in the file for `entries.py`, is `.withBody(BodyPlan.JELLYFISH)` with `withTentacles`, `SwimStyle.DRIFTING` or `FLOATING`, `Guild.DRIFTER` and lengths that
count the width of its bell. `tools/species/jellykit.py` builds bells, arms and tentacles, `moon_jellyfish.py` is the example, and
`JELLYFISHES` in `tools/items.py` lists it. Its movements are `idle`, `swim`, `flop` and `book`, which draws in long tentacles for the
page of the guide. Its texture may have clear pixels, so look at it against open water and against the ground.

A whale is `.withBlow(new Blow(…))`, which also sets `BodyPlan.WHALE`. Its tail beats up and down, `gape` opens the lower jaw, and `flop` is a slow
heave on land. Ask the agent where the blowhole is, ahead of the middle and above the origin, as shares of the length. Every species from 5 m on is a giant
by itself; "Giants" in `docs/behaviour.md` says what that changes. In `WildlifeEntities` it is registered with `giant(…)`, its box is as wide and high as the
body, not 0.65 × the length, and `GIANTS` in `tools/items.py` lists it. `highest` in its `Habitat` has to exceed the height of its body, and
`withAtMost` keeps it rare. Look for it in the game in deep water that is really wide.

Some animals need movements beyond the usual ones, which `WildFish` plays by the `Posture`. Ask for them in the brief:

- Males that are built differently (`body_male`) and light organs (`lure_glow`): `docs/models.md` says how the
  bones are named. Ask for a preview of the male and one in the dark (`--male`, `--light dark`).
- `SwimStyle.BURROWING`: `burrow` (front part out, y = 0 is the ground, the body crosses it at the origin) and `hide` (all of it
  below y = 0). Ask how high it stands out as a share of its length; the box that can be hit takes 0.3.
- `SwimStyle.WALKING`, with `base = "WildWalker"` in the file for `entries.py`: `idle`, `walk_left`, `walk_right` (sideways, for exactly
  1.0 lengths per second), `threat` and `flop` (held by a hunter), feet at y = 0. No `swim`, `dart` or `gape`. Add the name to `WALKERS` in
  `PlaybackTest` and, for a crab, to `CRABS` in `tools/items.py`.
- `BodyPlan.TURTLE`: `crawl` and `rest` on the ground, y = 0, instead of `flop`. Add the name to `ON_LEGS` in `PlaybackTest` and to `TURTLES` in
  `tools/items.py`. Tell the agent that the length is that of the shell alone. A `NEWT` needs the same (`NEWTS`), as does a `CRAYFISH`, with `jet` (root turned by 180°, tail ahead) besides and
  without `gape` (`LONG_TAILED_CRUSTACEANS`). `withAshore` says when one leaves the water by itself.
- `BodyPlan.PRAWN`: `crawl`, `rest` and `jet` (turned round as well) beyond the usual ones. `BodyPlan.SAND_PRAWN`: `buried` besides (y = 0 is the ground, at some 70 % of the height of the body).
- `BodyPlan.SWIMMING_CRAB` with `SwimStyle.CRAWLING`: a fish, not a `WildWalker`, measured by the width of its shell. `crawl`, `swim` and `dart` turn the root by 90°, so that one side
  leads; `idle`, `rest`, `threat` and `flop` look ahead. It goes into `CRABS`. `BodyPlan.SQUID`: as a cuttlefish, without `rest` and `buried` (`SQUIDS`).
- `BodyPlan.STARFISH`, `URCHIN` and `SEA_CUCUMBER`, with `base = "WildWalker"`: only `idle` (`CREEPERS`). A `SEA_SPIDER`, measured by the span of its legs, needs `walk` too, drawn for its cruise speed.
- `BodyPlan.HORSESHOE_CRAB`, `ISOPOD` and `HERMIT_CRAB`, with `base = "WildWalker"`: `idle`, `walk` (head first, for exactly 1.0 lengths per second) and
  `flop`; a hermit crab also `hide`, drawn back into its shell (`CRAWLERS`). `BodyPlan` says what counts as their length and what they turn about.
- `BodyPlan.SEA_SNAIL`, with `base = "WildWalker"`: `idle`, which is also its creeping, and `hide`, drawn back into the shell, which lies on the ground (`SNAILS`).
  Its length is that of the shell. Nearly all are wound to the right: seen from above, the outer lip is on the right of the creeping animal.
- `BodyPlan.SCALLOP` with `SwimStyle.RESTING`: `idle` on the bottom, `swim` and `dart` clapping, `flop` lying still (`SCALLOPS`).
- `BodyPlan.SEA_SNAKE`: `flop` on land. `BodyPlan.SEA_KRAIT`: `crawl` (for 0.55 lengths per second) and `rest` instead, and the name in `ON_LEGS`. Both go into
  `SEA_SNAKES`, whose icons lie in bends: the script counts on the bones `trunk`, `rear` and `tail`, each with `_2` to `_4`, and `caudal_fin`.
  With `withDefence`, their `venom` comes with the bite and not from touching them.
- `withDigging`, for a fish that rests in the sand: `buried` (y = 0 is the ground, the body sunk below it with little more than the eyes out).
- `Defence.WARNS`: `threat`, the posture in which it warns, while it swims slowly.
- `Defence.CURLS`: `curl`, lying on the ground (y = 0) as a ring some 0.4 of its length wide, the tail over the eyes.
- `withClimbing` and `Ashore.CLINGING`, for one that holds on to rock with a sucker: `climb`, drawn as if on level ground (y = 0 is the rock). The game turns it upright.
- `SwimStyle.ROVING`: `idle` is a slow cruise with the body upright, which the field guide shows. `swim` may differ, as that of the great
  hammerhead, which lies on its side.
- `BodyPlan.PUFFER`: `puffed`. The ball is a bone that lies hidden inside the calm body and is scaled up only there,
  because icons draw the model without any movement.

## 3. Write the species

`scripts/entries.py` does steps 1 to 6, 8 and the tables of 9 from one description file, also for a single species; `--example`
prints one. What belongs where, with `<name>` such as `saddled_seabream`:

1. `biology/LaterSpecies`, the newest part of `biology/Species`, which inherits it because one class has no room for all: the `FishBiology`, the `Habitat` and the `FieldNotes`, with comments on sources and estimates.
   `biology/Broods`: a line with a comment on the source. `published` if place and age are known, `estimated` if only the
   place is, `guessed` if neither is. Without it the species fails `BroodsTest`.
2. `entity/<Name>`: a small class that names its biology and animation prefix.
3. `registry/WildlifeEntities`: entity type with its box at model length, `SPECIES` entry,
   spawn placement. This square box is the one the fish moves with: about 0.65 × the length in blocks, and
   1.1 × the height of the body's upper edge without fins. The perch of 25 cm has 0.16 × 0.09. What can be
   hit is a second box that turns with the fish; `bodyWidth` in `FishBiology` gives its width.
4. `registry/WildlifeItems`: spawn egg in the animal's main and marking colour, and in `spawnEggs()`.
5. `client/WildlifeClient`: renderer.
6. `models/item/<name>_spawn_egg.json`, and the names in `en_us`, `de_de`, `fr_fr`. Use the everyday name
   of each language, not a translation. French egg: `Oeuf d'apparition de …` or `d'…`.
7. Item and bucket: names in the three languages (`item.waterwildlife.<name>` and `<name>_bucket`), then
   `python tools/items.py --names`, which draws the icon from the model and writes loot table, tags and recipes. Run it
   again after every change of model or texture. German buckets are `<Name>-Eimer`, French ones `Seau de …`.
8. Field guide: `guide.waterwildlife.<name>` in the three languages, one or two short sentences of about
   110 characters, or 70 if its names take two lines each: how to tell the species from similar ones, and what is
   special about it. Only published facts.
   The rest of its pages follows from `FishBiology` and `Habitat`, so do not repeat it. `--names` reports a missing
   text, and `tools/items.py` adds the species to the advancement for the complete guide.
9. `docs/species.md` and `docs/mod-page.md`: a row in the species table; the current file in `changelogs/`: only if the species brings something new to the mod, see "Version and changelog" in `AGENTS.md`.
10. Tests: the published weight at a published length in `FishBiologyTest`; in `EcologyTest` a water it
   lives in and the nearest one it does not.

Choosing the habitat:

- **Realms:** `nativeTo` with every `Realm` it is native to: parts of continents for fresh water, seas for the sea, both
  for a wanderer. The comments in `ecology/Realm` tell the borders, and
  `docs/regions.md` where smaller parts of the world belong, such as Madagascar or New Zealand. Seas such as the Arctic exist only in their climate; do
  not name one whose climate the species does not reach. The guide colours them on its map. Introduced populations do not count, so rainbow trout is not European.
  `RealmsTest` fails for a species without one.
- **Temperature** follows the land for fresh water (taiga 0.25, plains 0.8, desert 2) and is a scale of its
  own for the sea (frozen 0, cold 0.25, temperate 0.5, lukewarm 0.75, warm 1). Values are averages of the
  surroundings, so leave a margin at both ends. A desert river averages about 1.6 and the regions beside it less
  than 1.5, not 2, so fish of the jungle stop at 1.25.
- **Group size** has to fit the limit of the guild, `Guild.usualLimit`, which all its species share. If a guild is full, do not cut the
  climate of a species: raise the limit of that guild.
  A scarce species with a large smallest group is missing from most stretches of a river, for each has a whole group or none:
  the salmon have 2.
- Species of one guild share its room. When adding to a guild, look at what that does to the others.
- **A species that lives alone must not fill a water** because the seed left out the others of its guild there: one of
  the plentiful species of that climate needs a `commonness` of 1, as the herring has. One that is scarce everywhere, as a
  sea turtle is, gets `withAtMost`: the rest of the guild's places then stay empty. The only
  cave fish of a realm needs 1 too, or some caves there stay empty for ever.
- **Neighbouring climates:** let the range end where the species of the next climate take over, and test that border:
  a reef fish of the warm sea (1) has to refuse the lukewarm one (0.75).

If the animal does something no species does yet, add it as a fact in `biology` that shared code reads
(as `Activity` was), not as an override in its entity class, so that the next species can have it too. That
covers how one animal moves and rests, as `SwimStyle.LURKING` does for the pike. Fish-eaters
get a `Hunting` (prey size as a share of their own length, daily ration, strike distance and success). A new
mechanic that changes other animals or the player's game is the user's decision: build the species without
it and say so. An example is an anemone as a block for clownfish. Venomous spines are a fact by now (`venom`), as is
poisonous flesh (`withPoison`, and `POISONOUS` in `tools/items.py` for a fish), leaping out of the water in fright (`withLeap`) and
the body of an octopus (`body`).

The guide shows some of these facts. A new value of `Activity`, `SwimLevel`, `WaterKind`, `Climate` or `SpawningPlace` needs its text
there in three languages (`TranslationTest` checks this). A new kind of fact needs a line in
`client/guide/SpeciesPages` if it is published and tells the player how the animal lives. Our own estimates, such as
speeds and shoal sizes, stay out of the guide.

Then `python tools/check.py --quick`, and `python .claude/skills/add-species/scripts/pages.py <name> [<name> ...]` (names with spaces between them, and after a first
build in this checkout, which fetches the font): it breaks
the lines of the field guide as the game does, in all three languages, and reports a page whose text does not fit. Shorten
the text or name fewer foods until it reports none.

## 4. Test it in the game

Clients run on ports 9896 (NeoForge) and 9897 (Forge). Check on NeoForge; `tools/check.py` covers Forge. Start
both with `--both` only if the species needed something that differs between the versions, and check that part there.
If you have joined, `sessions.py list` names your port: write it instead of 9896 below.

```
python .claude/skills/add-species/scripts/clients.py start --stand-in
python .claude/skills/add-species/scripts/habitat.py 9896 <name>[,<name>...] --region eastern_atlantic --biomes ocean --at 3000,3032
python .claude/skills/add-species/scripts/look.py 9896 <name>[,<name>...] <scratch>/shots --only single,hitboxes,guide
python .claude/skills/add-species/scripts/clients.py stop
```

Starting takes half a minute, pictures about 20 seconds a species, a visit about 10 seconds a place. Several species with commas share one world. After a
correction, `look.py … --only single,guide` takes just the pictures concerned.

**The game shows only what no test can.** The last batch lost most of its time to visits and pictures that proved nothing new. So:

- **One right water and the nearest wrong one**, for all species together. That spawning works at all has to be seen once. Which species
  the seed leaves out of a water is a rule without Minecraft: `RealmsTest.everySpeciesLivesSomewhere` finds each of them a water in
  seconds. Do not visit more worlds until every species has turned up; name those not seen in the report.
- **The right water last**, because the night line is taken there. In the wrong one it says nothing.
- **Three kinds of pictures for a usual fish:** `single`, `hitboxes`, `guide`. Take `sizes`, `shoal` and `land` only where they can show something
  new: another body plan, unusual fins, large differences between small and large ones, or a new movement on land.
- **Look at pictures together:** put the same view of all species into one contact sheet, and open a single picture only where the sheet
  leaves a doubt.
- **Collect all faults, then restart once,** and look only at what was corrected.

`--stand-in` lets a species without a model borrow the perch's, in the build folder only, so spawning can
be tested while the model is being made. Stop the clients before every rebuild: a client that keeps
running shows the old build, and that has cost hours.

- **Habitat:** visit a water where it belongs and the nearest one where it does not, more only if its habitat is unusual. `--biomes` finds seas
  and swamps; rivers and lakes need `--at`, because no biome says "lake" and a river biome says nothing
  about its climate. Write negative ones as `--at=-32,10976`. Known places in seed 1: temperate river 3000,3032; river and lake -3840,2852; cold
  river -484,-740; desert river -32,10976; jungle river 6184,744; lukewarm coast with a river mouth 6800,800;
  warm sea with coral reefs 291,10798. A large swamp: `--seed 2 --at=-288,1824`.
  Most waters near a jungle are too cool for fish that need 0.91 or more, as is `--pond jungle` with 0.76. `--seed 3 --biomes jungle,sparse_jungle,mangrove_swamp` is warm enough.
  For still water in any other climate, such as a savanna, `--pond savanna_plateau` digs one there. Do not take a biome that lies
  on the coast there, as the `savanna` of seed 1 does: the pond would be counted as sea.
  For caves, `--cave plains` digs a dark flooded hall below that biome. Fish of `WaterKind.CAVE` come only while the player is below
  the ground too.
  Visit warm seas by these coordinates, never with `--biomes warm_ocean`: seed 1 has none near its start, and the
  search blocked the server until the client hung.
  A script of your own should wait some 500 ticks before it leaves a world, and `timeout` should not cut it off: leaving while chunks
  still load can catch Minecraft in an endless loop at "Saving worlds". Then end that client by its process id; it is no fault of ours.
  Expect the count to reach the limit within about ten seconds in the right water and 0 in the wrong one,
  with vanilla fish and the other species still there.
- **Region:** `--region` gives the waters visited one of the species' own realms; without it, most places belong to others and
  show 0. That the seed brings the species somewhere without it is the matter of `RealmsTest`.
- **Reading a 0:** "0 of 0" in a suitable water can mean that the seed left the species out there, as
  `commonness` says; only small fish are always present. See whether `community` lists it. If the unit tests pass, that
  is no fault and needs no other place. "0 of 12" with a small `area` means the chunks were still loading. At a border between two
  climates a few strays are normal.
- **Behaviour:** the night line, taken at the last place, shows whether it rests or stays active. Shoals
  should stay together.
- **Hitbox:** the `hitboxes` picture of `look.py` shows three headings. Snout and tail should be inside, with
  little empty water beside the fish; at 45 degrees a box along the axes cannot be tight.
- **Young:** a species `withYoungColours` gets pictures `young_…`: the change, one close by and some among the others.
- **Tentacles:** an animal `withTentacles` gets a picture `whole` that shows them to their ends.
- **Field guide:** the `guide` picture shows its pages as caught, in English. The animal has to fit its frame. The
  climate, waters and coloured parts of the map have to be right, for they come from the `Habitat`. A body plan far from a fish may need another
  angle in `client/guide/Portrait`.
- **Names:** `look.py` searches the creative inventory for the Latin and the English name; both must be found.
- **Not here:** German and French. `TranslationTest` finds missing texts and `pages.py` those that are too long. Switch
  the language of a running game only after a change to the guide's code, and wait until Mojang's logo is gone.

## 5. Judge the look

When the agent reports, look at its previews yourself, rebuild, and take pictures with `look.py`. Compare
them with the photos: outline, head, eye, fins, marks, colours, size beside a cod and the perch. The
picture from the plain side matters most. The first perch had a correct pattern and still looked "pretty
much 2D" to the user.

Send corrections to the same agent, which still knows the fish. Small ones, such as a colour, are quicker
to do yourself in the generator script. Never edit the generated files by hand.

## 6. Finish

- `python tools/check.py` passes. Once, here at the end: it runs what the species can break, on both versions.
- Commit, on `master` if "Where to work" allows it, in English and without AI attribution. Then run the generators in `tools/species/` of
  **your** species and `tools/items.py --names`: `git status` has to stay clean. All generators and `--all` only after a
  change to the shared modules there, for that takes minutes.
- Show the user pictures from the game: side, three-quarter view, sizes, shoal. Report the facts, what is
  estimated, what was checked on which version, and what is still weak. Then wait for their feedback.
- If something here was wrong or missing, correct this skill in the same change.
