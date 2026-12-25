# Fishing, keeping, diving and the field guide

## Catching and keeping

A caught fish stays the individual it was: its length goes with it into the item, the bucket and back into
the water. Lengths of items are rounded to whole centimetres, so that equal fish stack. The tooltip shows the
Latin name, the length and the weight that follows from it.

**Fillets.** A killed fish drops itself. Crafting cuts it into `√(mass / 100 g)` raw fillets, at least one: a perch
of 22 cm gives 1, a pike of 110 cm gives 9. Fillets feed like cod; a whole fish is neither eaten nor cooked.

**Fishing.** `fishing/Bait` watches each bobber in water. Vanilla's waiting time stays, with rain, Lure and all.
Meanwhile wild fish within 10 blocks that see the bait may come and hover around it, up to five. One of them bites
in place of vanilla's trail of bubbles, and exactly that fish is reeled in. If the player is too slow it darts off
and startles the others. 15 of 100 bites are no fish but vanilla's junk and treasure.

Where no fish is near, vanilla's trail comes as usual. What was a fish in vanilla's table is then drawn from the
species of that water, by the same community the spawner uses; those at rest at that hour bite five times less.
Half of these fish stay vanilla's, or none of a kind whose spawning the config turns off. Where none of our species live, the catch is
vanilla's.

**Buckets.** A water bucket picks up a fish of up to 40 cm, with its length, health, hunger and name. Set free, it
stays for good, does not count towards the wild ones and is not hunted.

## Aquariums and breeding

A kept fish is one that did not settle by itself: from a bucket, an egg, a command, or born in a tank. `entity/Keeping`
holds what only they need; wild ones have none of its cost.

**Tanks.** `world/Tank` is the connected water around a fish: its cells, volume, longest straight way, warmth and what
there is to spawn on. `world/Tanks` measures it once for all fish in it and again after ten seconds. Water of more than
`largestTank` blocks counts as open, and fish behave there as in the wild. In a tank `PaceGoal` takes the place of
`CruiseGoal`: it picks places the fish can reach without touching the glass, glides in between and pauses. Shoals spread out,
follow only leaders in the same water, and take fright only if one of them is hurt or someone swims right up to
them. No fish starves or dies in a small tank; it only stops growing and does not breed.

**Breeding** needs all of these at once (`ecology/BreedingNeed`):

| Need | Rule |
| --- | --- |
| Room | A cube five body lengths wide for each fish and each young, grown up, and at least 0.1 blocks. The longest way through the water has to be three body lengths |
| Company | Two grown-ups, or four of a species that lives in shoals; male and female where they look different |
| Place | What the species spawns on: plants, soft bottom, rock and wood, or open water. The block tags `spawning/plants`, `spawning/bottom` and `spawning/rock` say what counts |
| Warmth | The climate of its `Habitat`. Each magma block, lava or campfire within two blocks of the water warms it by 0.25, ice and snow cool it as much, up to 1.5 (tags `warms_tank`, `cools_tank`) |
| Food | Something thrown into the water within the last two days: seeds, bread and water plants for those that eat plants, raw meat and fish for the others (item tags `fish_food/plant`, `fish_food/animal`) |

A pair then swims circles around each other above the place, and half a day later two or more young appear there. Sneaking
and using the field guide on a kept fish tells which needs are met (`guide/TankReport`).

**Growing.** Young start at 15 % of the usual length and are grown up at 70 %, after 2 to 10 days: three times the root of the
years the species takes in nature. Fish keep growing slowly afterwards, as long as the tank has room for it. Days pass
for them also while nobody is near. `biology/Broods` lists place and maturity of each species with their sources; the field
guide names the place only where it is published. The rules are in `ecology/TankRules`.

**Aquariums** (`aquarium/`) are blocks of thin glass in a dark or a wooden frame. They join on all six sides into one tank of any
shape; sneaking while placing keeps a block apart. `AquariumBlock` keeps in its state to which sides it is joined, whether
there is water in it and whether it is lit, so `Tanks` reads the shape from there. The water is a fluid state like that of a waterlogged block,
but drawn by our own model (`client/aquarium/AquariumMesh`) and clear. Mixins keep vanilla, Sodium and Embeddium from
drawing theirs.

| Click with | Effect |
| --- | --- |
| Empty hand | Opens the window: who lives there and how it fares, the food, the light |
| Water bucket, bucket | Fills or empties the whole tank, the latter only if nobody lives in it |
| Fish in a bucket | Sets it free, and says so if the tank does not suit its size |
| Blocks of the tags `aquarium/ground` and `aquarium/decoration` | Cover the floor of one block and stand on it. They count as places to spawn. Sneaking with an empty hand takes them back |
| Food | Goes into the store. Whenever a hungry animal likes it, a morsel falls into the water |
| Hatch | Goes into a side or the floor where the tank is 2×2×2 blocks. A click takes you through it, sneaking takes it off |

If a block is taken away, its neighbours close with glass, and the animals in it move over. A fish keeps to the parts where it can turn
round (`Tank.cellsFor`), so a pike of more than about 67 cm stays out of a tunnel one block wide. The small aquarium, half a block wide, is for one fish of up to 8 cm. That is
no entity but its bucket, drawn by `CubeRenderer`, and everything in it stays when it is picked up.
`python tools/aquariums.py` writes textures, models, recipes and loot tables.

## Diving

Four things help to watch animals under water. None protects from anything, and without them all is as in vanilla.

| Gear | Effect |
| --- | --- |
| Diving tank (chest) | Its wearer breathes from it while there is air, then holds the breath as usual. A new one is empty |
| Hand pump | Fills the tank on its user's back in ten seconds, above water |
| Diving mask (head) | Clear sight at once instead of after 30 seconds. The field guide knows animals from 16 blocks instead of 12, as everything looks a quarter nearer |
| Diving fins (feet) | A quarter faster in water, slower on land |

`diving/DivingRules` holds all numbers, with their sources. Air lasts 60 minutes at rest near the surface, 20 swimming and 6
sprinting; half of that at 10 blocks and a quarter at 30. Whoever can breathe by a potion or a conduit uses none. There is no
decompression and no harm from depth. The gauge above the air bubbles turns red in the last quarter.

**Shyness.** `diving/Divers` measures how fast each player really moves. Fish of open water let one who drifts come to 1
block, one who swims calmly to 1.8, and one who sprints to 3.5, times their own fear. Breathing out from a tank adds a quarter for a
moment. Where a species is overfished it keeps up to half as much more distance, until it has recovered. Whales, large sharks and
animals in tanks behave as without all this.

`client/diving` draws the gear on players and armour stands and the gauge. `python tools/diving.py` writes textures, models and
recipes; its boxes must match `DivingGearModel`.

## Field guide

A book and an ink sac make the field guide. What it tells belongs to the player and not to the book: it survives
death, a second copy shows the same, and on a server everyone has a journal of their own (`guide/Journal`, saved with
the player). A species has three stages:

| Stage | How | What the guide shows |
| --- | --- | --- |
| Unseen | | A dark outline, the kinds of water it lives in and the map of where it is native |
| Watched | Keep a wild one in view for about two seconds, within 12 blocks, 16 with a diving mask or 48 with a spyglass, or kill one | The moving animal, names, a short text, waters, climate, size and way of life |
| Caught | By rod or bucket | Also the longest catch, with weight and day |

The guide need not be carried for this. A fish that was set free from a bucket counts for neither.

The book opens at a table of contents: each region with the number of species seen there leads to its chapter, a list
with a small map. `client/guide/Chapters` makes one for every `Realm` that has species. A species native to several is
in each of their chapters and counts there, but has its own pages only once.

Used on an animal within six blocks, the book opens at the pages of its species, a dark outline if it was not watched yet.
Otherwise it opens where it was closed, until the player leaves the world.
The arrow in the upper left corner leads back through the pages that were open before, one by one, until the book is closed.
The mouse wheel turns pages too; all that it turns at a stretch is one step back.

**A closer look.** A click on the picture of a species that was watched shows the animal by itself (`client/guide/AnimalScreen`): drag to
turn it, with the right button to move it, the wheel or Page Up and Page Down to zoom, the arrow keys to turn it too. Its buttons go
through the movements in its animation file, through female, male, rare colour and young, and through the regions it is native to, back with Shift.
Each region has a picture, and the deep sea and caves one for all (`client/guide/Scenery`). `tools/scenery.py` builds these scenes in the game
and photographs them: small ones for the mod, large ones in `tools/photos` for the browser. A new movement needs a text and its place in `AnimalScreen.MOVEMENTS`, and a new `Realm` needs a scene.

**In a browser.** `tools/browser_guide.py` makes the contents of a [browser version](https://fenrir-netz.duckdns.org/games/minecraft/water-wildlife) from the mod: the
running game writes down all that the guide would say and show (`client/guide/GuideExport`, action `waterwildlife.export_guide`), and the tool adds models, movements, textures and the
photos of the regions at their full size. It has nothing of its own and shows every species, for it knows no journal. Each release gets these contents
([Releasing](releasing.md)), and the web server takes them over by itself. New species, regions, looks and movements need no change there; a region without a large photo
shows its small one. The page and its viewer, which has to draw as `AnimalScreen`, `Portrait` and `animation/Playback` do, are in the repository of the web server. If
the page has to change before it can read new contents, raise `FORMAT` in the tool and there: until the server has the new page, it keeps to the old contents.

**Search.** The field on the contents page, or Ctrl+F from any page, finds species by their common name in the player's language or
their Latin name, without regard to accents, capitals and hyphens (`client/guide/NameSearch`). Enter opens the first one. Only species
that were watched are found, because the search would otherwise name what the lists keep secret.

**Lists.** A hook in the margin marks a species that was caught, and the pointer on it shows the longest catch. The button at the foot
of the list goes through the filters: all, seen, not seen yet, not caught yet (`client/guide/SpeciesFilter`). "Not caught yet" leaves
out what neither rod nor bucket can catch, such as whales. The counts are always those of all species.

Below the regions, the contents name the one that each kind of water around the reader belongs to. Whoever holds the book
also reads it above the hotbar, for the nearest water, when taking it in hand and on entering another region
(`guide/LocalWaters`). Both leave out the realms that only fill in, and everything where regions do not apply.

Operators, and players in a world with cheats, can show everything that is still hidden:

```
/waterwildlife guide reveal on
```

`off` hides it again. Every species then counts as watched in the guide, but nothing is written into the journal: what the
player discovers meanwhile is kept, and no advancement is awarded for the rest. The switch belongs to the player, like the
journal; a selector at the end, such as `@a`, turns it for others.

The option `fieldGuide.revealAllSpecies` does the same for everyone from the start. The command then still decides for single
players: a choice that differs from the option is kept, and everyone else follows the option.

The facts come from `FishBiology` and `Habitat`, so the guide cannot contradict the animals; a species adds only the
short text `guide.waterwildlife.<name>`. The map colours the realms of its `Habitat`, not its exact range; the pointer on
it shows their names. `tools/world_map.py` draws it, with a picture for each `Realm`. Numbers that are our estimates, such as speeds and shoal sizes, are left out.

`guide/Watching` looks through the eyes of each player twice a second. The server owns the journals and sends one
when its player opens the book. Seven advancements have a tab of their own; `tools/items.py` writes them, and the
code awards their criteria by name.

Below the search field of the contents stands how many of the [events](spawning.md#events) the reader has witnessed. The pointer shows their names, and for the others when
and where to look. An event counts as witnessed when an animal that came for it was watched (`Journal.keyOf`). The pages of a species say in which events it takes part. Where the facts would not fit above the map, that page is printed in smaller letters (`Print.fit`).
