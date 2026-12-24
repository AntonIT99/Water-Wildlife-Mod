# Water Wildlife

A vanilla+ Minecraft mod that adds real aquatic animals to the waters they belong in: rivers, lakes
and oceans. One `master` branch builds it for two versions.

| Module | Minecraft | Loader | Java | GeckoLib |
| --- | --- | --- | --- | --- |
| `neoforge-1.21.1` | 1.21.1 | NeoForge | 21 | 4.9 or newer 4.x |
| `forge-1.20.1` | 1.20.1 | Forge | 17 | 4.8 or newer 4.x |

GeckoLib is required on client and server.

## Building

```powershell
./gradlew build
```

Builds and tests both versions. The jars are in each module's `build/libs`. Prefix a task with a
module to run it for one version only:

```powershell
./gradlew :neoforge-1.21.1:runClient
```

```powershell
./gradlew :forge-1.20.1:runClient
```

## Layout

| Path | What is there |
| --- | --- |
| `common/` | Shared code, assets and tests. Compiled into both modules, once against each Minecraft. |
| `<module>/src/main/java/.../platform` | What differs between the versions. Both modules have the same class names here, so shared code can call them. |
| `gradle/shared.gradle` | Build logic both modules apply. |
| `tools/` | Helper scripts. |

`common/` is a source folder and not a Gradle module, because vanilla itself differs between the two
versions. IntelliJ assigns a shared folder to only one of the two modules, so its editor checks shared
code against one version; `./gradlew build` checks both.

## Configuration

`config/waterwildlife-common.toml`, read again whenever it is saved:

| Option | Default | Effect |
| --- | --- | --- |
| `spawning.disableAllOtherAquaticSpawns` | `false` | Stops every aquatic mob but ours from spawning naturally in the Overworld, those of other mods included: all that spawns in water, so drowned and guardians too, and turtles. The rod then catches other fish only where no fish of this mod lives. Existing mobs, spawn eggs, buckets, spawners and commands are unaffected. |
| `spawning.disableVanilla.<mob>` | `false` | The same for one vanilla mob, in every dimension: `cod`, `salmon`, `tropical_fish`, `pufferfish`, `squid`, `glow_squid`, `dolphin`, `axolotl`, `turtle`, `drowned` or `guardian`. |
| `spawning.areaSize` | `192` | How wide the area around each player is in which animals settle, in blocks, from 128 to 320. The limits below grow and shrink with it, so twice the width means four times the animals and server time. It never reaches beyond the simulation distance of the server, and follows that when it changes: 5 chunks make it 160 wide. |
| `spawning.maxPerPlayer.<group>` | see effect | Most animals of one group that settle around one player by themselves in an area of the usual size: `small_fish` 65 (also medium ones, up to about 40 cm), `large_fish` 18, `predator` 12, `bottom_dweller` 18, `drifter` 8 (jellyfish), `giant` 5, `shark` 6. The species of a group share its number, so a lower one makes waters emptier but not poorer in species. `0` turns a group off. |
| `spawning.additionalDimensions` | `[]` | Dimensions besides the Overworld where animals settle and bite, such as `["twilightforest:twilight_forest"]`. Elsewhere the rod catches what vanilla gives. Buckets and spawn eggs work in every dimension. |
| `spawning.nativeRegions` | `true` | Every water takes its animals from one part of the real world, so that European and American fish do not share a lake. If `false`, all species that suit a water may live there together. |
| `spawning.nativeRegionSize` | `1500` | How large the areas of one region are on average, in blocks. |
| `populations.enabled` | `true` | Waters remember what players take. If `false`, whatever is caught is simply replaced. |
| `populations.fishPerVisibleFish` | `10` | How many animals live in a water for each one that swims there. The higher, the less a single catch matters. |
| `populations.lowestLevel` | `0.25` | Part of the usual number of a species that always remains. |
| `populations.recoverySpeed` | `1.0` | `2` is twice as fast, `0` is never. |
| `populations.countAllDeaths` | `false` | Also counts accidents, killing machines and fishing machines. An animal eaten by another of this mod never counts. |
| `populations.fewerBites` | `true` | Fish bite less often where few are left. |
| `populations.predatorInfluence` | `1.0` | How strongly predators and prey affect each other's number. `0` is not at all. |
| `populations.showHint` | `true` | Tells a player who fishes where less than half of the fish are left. |
| `populations.speciesCanDieOut` | `false` | A species disappears for good from a region once the last one is taken. `lowestLevel` then has no effect. |
| `fieldGuide.showRegion` | `true` | Tells a player who holds the field guide which region the nearest water belongs to, when taking it in hand and when that changes. |
| `defence.animalsBite` | `true` | Some animals bite once when they are hurt, cornered or pressed on in spite of a warning. If `false`, they only warn and flee. On Peaceful they never bite. |
| `defence.biteStrength` | `1.0` | How strong bites are. At `1` a shark of 130 kg takes four hearts of a player without armour, most others far less. |
| `diving.airSupply` | `1.0` | How long the air in a tank lasts. `2` is twice as long, `0` is for ever. |
| `diving.depthInfluence` | `1.0` | How much faster air is used up in the depth. `0` is not at all. |
| `diving.shynessInfluence` | `1.0` | How much speed, bubbles and overfishing change the distance at which animals flee. `0` is not at all. |
| `aquariums.calmBehaviour` | `true` | Kept animals mind the walls of their tank, swim calmly and get used to people outside it. Kept are those from buckets, spawn eggs, commands and tanks. If `false`, they behave as in open water. |
| `aquariums.largestTank` | `4096` | Waters of more blocks than this are no tanks: kept animals grow there but do not breed. A higher number costs more server time. |
| `aquariums.breeding` | `true` | Kept animals breed in tanks. |
| `aquariums.breedingInterval` | `3.0` | Days until a pair can breed again. |
| `aquariums.broodSize` | `6` | Most young of one pair at a time. |
| `aquariums.maxAnimalsPerTank` | `40` | With this many animals in a tank none breed any more. |
| `aquariums.spacePerAnimal` | `1.0` | How much room each animal needs to grow and breed. `2` is twice as much, `0` is none. |
| `aquariums.breedingNeedsWarmth`, `breedingNeedsPlace`, `breedingNeedsFood` | `true` | Each turns one of the needs for breeding off. |
| `aquariums.growthSpeed` | `1.0` | `2` is twice as fast, `0` is never. |
| `aquariums.huntersEatKeptAnimals` | `false` | Hunters eat kept animals too. |

## Models and textures

Models are GeckoLib models and may mix cubes with free-form meshes of triangles and quads. In
Blockbench, use a Bedrock entity model with the **Meshy** plugin, and export the geometry to
`common/src/main/resources/assets/waterwildlife/geo/entity/<name>.geo.json`. No editing is needed: the
build converts the mesh to the form GeckoLib reads, and `MeshModelFactory` turns it into drawable faces.

- Model at real size, 16 units to the block: a 25 cm perch is 4 units long. The game scales it for
  smaller and larger individuals, so state the length it was built at in the species' `FishBiology`.
- Detail comes from the texture, not from scaling. A texture may have any resolution, whatever the size
  of the model. Pixels are either opaque or fully transparent. Only jellyfish (`BodyPlan.JELLYFISH`) may have clear ones.
- A mesh belongs directly in the bone that moves it.
- Every face is shaded flat, as on Minecraft's own models.
- A fish shorter than 32 pixels on the screen is drawn with a simpler skin of about a third of the faces.
  It lies in the same model and uses the same texture and animations: what hangs on the bone `body_far`,
  a child of `body`, replaces from afar what hangs on `body` itself. A `_far` bone without faces hides its
  parent's, and a bone without a `_far` child looks the same from everywhere.
- Males that are built differently, as in anglerfish, have bones of their own in the same way: `body_male`, a child of
  `body`, replaces it and its `_far` version on a male. Without faces it hides what a male lacks. `Model.male` in
  `meshkit.py` holds them.
- What hangs on a bone named `…_glow`, such as `lure_glow`, gives light: it is as bright in the dark as by day.

A species whose large males have colours of their own states their `maleLength` in its `FishBiology`, or `withSmallMales()`
if males are the smaller sex, and has a
second texture, `<name>_male.png`, for the same model. The field guide then shows both sexes, and the item and the
bucket of a male have icons of their own.

A species whose young have colours of their own says so with `withYoungColours(8, 4, 8)`: until 8 cm, from 4 cm on in the wild,
and one in eight there. It has a texture `<name>_young.png` for the same model. Each one changes its colours when it reaches the
length, also in an aquarium. The field guide shows a young one beside the grown-up, and its item and bucket have icons of their own.

A species that now and then has another colour says so with `withVariant("gold", 100)`, one in a hundred here. It needs a
texture `<name>_gold.png` for the same model and a spawn egg `<name>_spawn_egg_gold`, registered with `variantEgg` in
`WildlifeItems`; the usual egg always gives the usual colour. `tools/items.py` makes the icons. Young have the colour of
one parent, and `/summon waterwildlife:<name> ~ ~ ~ {Variant:"gold"}` brings one too. The field guide shows the first
rare colour if the sexes look alike.

The assets of a species are generated by its script in `tools/species/`, for example
`python tools/species/european_perch.py`. The modules beside it build meshes, paint textures, write
animations and render previews without the game. They also derive the simpler skin from the full one, so
nobody has to model it (`Model.add_far` in `meshkit.py`).

Everything that follows from the list of species comes from `python tools/items.py`: the icons, drawn from the
models, the item models, and for each version its loot tables, tags, recipes and loot modifiers. Run it after
adding a species or changing a model or texture; `--names` also prints which names and guide texts are missing.

A fish needs the animations `animation.<name>.idle`, `swim`, `dart` (fleeing) and `flop` (out of water).
One that hunts also needs `gape`, which only opens the jaw. Which one plays follows from how fast the
fish is seen to move.

GeckoLib loads and draws the models, but `WildFishModel` moves their bones, with the classes in `animation`:
GeckoLib's own animation step costs as much as all the rest of drawing a small fish. So an animation file may hold only loops
with plain numbers, linear between keyframes, without formulas (Molang) or easings.

## Species

| Species | Lives in | Lengths | Behaviour |
| --- | --- | --- | --- |
| European perch, *Perca fluviatilis* | Lakes, ponds, rivers and swamps of cold and temperate climates | 12–45 cm, rarely to 60, mostly around 22 | Shoals by day, alone from 35 cm; rests on the bottom at night |
| Saddled seabream, *Oblada melanura* | Coasts and shallow seas of lukewarm oceans | 10–34 cm, rarely to 36.6, mostly around 20 | Shoals of 8–24 in open water, day and night |
| Two-banded seabream, *Diplodus vulgaris* | Coasts and shallow seas of lukewarm oceans | 10–40 cm, rarely to 45, mostly around 22 | Groups of 4–14 near the bottom by day, alone from 33 cm; rests at night |
| Northern pike, *Esox lucius* | Lakes, ponds, swamps and rivers of cold and temperate climates | 20–110 cm, rarely to 150, mostly around 50 | Alone; hangs still among water plants for minutes at a time; rests at night. Hunts fish up to 45 % of its own length |
| Common roach, *Rutilus rutilus* | Lakes, ponds, rivers and swamps of cold and temperate climates | 8–40 cm, rarely to 50, mostly around 20 | Shoals of up to 24 at all depths, day and night; the pike's natural prey |
| Mediterranean damselfish, *Chromis chromis* | Coasts and shallow seas of lukewarm oceans | 6–18 cm, rarely to 25, mostly around 12; young from 2 | Shoals of 8–24 in open water by day; rests at the bottom at night. Below 4 cm glowing blue |
| Mediterranean rainbow wrasse, *Coris julis* | Coasts and shallow seas of lukewarm oceans | 7–24 cm, rarely to 30, mostly around 14 | Small groups near the bottom by day; from 18 cm males in bright colours of their own, alone; rests at night |
| Salema, *Sarpa salpa* | Coasts and shallow seas of lukewarm oceans | 12–45 cm, rarely to 51, mostly around 25 | Shoals of 6–18 near the bottom by day; rests at night |
| Dusky grouper, *Epinephelus marginatus* | Coasts and shallow seas of lukewarm oceans, from 4 m of depth | 20–120 cm, rarely to 150, mostly around 60 | Alone; stays in one place for minutes at a time; rests at night. Hunts fish up to 35 % of its own length |
| Yellowmouth barracuda, *Sphyraena viridensis* | Coasts and shallow seas of lukewarm oceans, from 5 m of depth | 20–120 cm, rarely to 128, mostly around 50 | Schools of 4–7 in open water, day and night. Hunts fish up to 35 % of its own length, and stays with its school |
| Red scorpionfish, *Scorpaena scrofa* | Coasts and shallow seas of lukewarm oceans, from 8 m of depth | 12–50 cm, mostly around 30 | Alone; lies on the bottom day and night, and lets divers come very near. Strikes at fish up to 40 % of its own length that come within 2.5 blocks. Its spines are venomous |
| Mediterranean moray, *Muraena helena* | Coasts and shallow seas of lukewarm oceans, from 4 m of depth | 30–150 cm, mostly around 80 | Alone; roams the bottom at night and lies in a sheltered place by day. Hunts fish and octopuses up to 30 % of its own length |
| Common octopus, *Octopus vulgaris* | Coasts and shallow seas of lukewarm oceans | 25–130 cm with its arms, rarely to 180, mostly around 70 | Alone; creeps over the bottom at night, with many stops, and lies in a sheltered place by day. Jets away backwards behind a cloud of ink |
| Ornate wrasse, *Thalassoma pavo* | Coasts and shallow seas of lukewarm oceans | 6–26 cm, mostly around 14 | Groups of 3–8 near the bottom by day, alone from 18 cm; rests at night. Males from 18 cm |
| Painted comber, *Serranus scriba* | Coasts and shallow seas of lukewarm oceans | 8–34 cm, rarely to 36, mostly around 18 | Alone near the bottom; stays in one place for minutes at a time; rests at night |
| Striped red mullet, *Mullus surmuletus* | Coasts and shallow seas of lukewarm oceans | 9–40 cm, mostly around 24 | Groups of 2–5 near the bottom by day; rests at night |
| Swallowtail seaperch, *Anthias anthias* | Shallow and deep seas of lukewarm oceans, from 11 m of depth | 6–26 cm, rarely to 27, mostly around 14 | Shoals of 6–18 near the bottom by day; rests at night. Males from 18 cm |
| Ocellaris clownfish, *Amphiprion ocellaris* | Coasts and shallow seas of warm oceans | 4–11 cm, mostly around 8 | Groups of 2–5 that never leave their home, a coral if there is one within 8 blocks; rests at night |
| Regal blue tang, *Paracanthurus hepatus* | Coasts and shallow seas of warm oceans, from 3 m of depth | 8–31 cm, mostly around 20 | Groups of 3–10 near the bottom by day; rests at night |
| Moorish idol, *Zanclus cornutus* | Coasts and shallow seas of warm oceans | 10–23 cm, mostly around 19 | Alone or in twos and threes near the bottom by day; rests at night |
| Emperor angelfish, *Pomacanthus imperator* | Coasts and shallow seas of warm oceans, from 3 m of depth | 12–40 cm, mostly around 28; young from 4 | Alone or in pairs near the bottom by day; rests at night. Below 12 cm dark blue with white rings |
| Bullethead parrotfish, *Chlorurus spilurus* | Coasts and shallow seas of warm oceans | 10–40 cm, rarely to 48.6, mostly around 24; young from 3 | Groups of 4–10 near the bottom by day; from 27 cm males in blue and green, alone; rests at night. Below 7 cm striped lengthwise |
| Red lionfish, *Pterois volitans* | Coasts and shallow seas of warm oceans | 12–45 cm, rarely to 45.7, mostly around 26 | Alone; hovers in one place for minutes at a time, day and night. Hunts fish up to 40 % of its own length. Its spines are venomous |
| Largemouth bass, *Micropterus nigricans* | Lakes, ponds, swamps and rivers of temperate and warm climates | 15–65 cm, rarely to 97, mostly around 35 | Alone; stays in one place for minutes at a time; rests at night. Hunts fish up to 45 % of its own length |
| Pumpkinseed, *Lepomis gibbosus* | Lakes, ponds, swamps and rivers of temperate climates | 5–25 cm, rarely to 40, mostly around 12 | Groups of 3–6 near the bottom by day; rests at night |
| Channel catfish, *Ictalurus punctatus* | Rivers, lakes, ponds and swamps of temperate climates, from 2 m of depth | 20–100 cm, rarely to 132, mostly around 45 | Alone near the bottom, day and night |
| Rainbow trout, *Oncorhynchus mykiss* | Rivers, lakes and ponds of cold climates | 12–65 cm, rarely to 123, mostly around 28; young from 5 | Alone or in loose groups of up to 4 by day, alone from 35 cm; rests at night. Below 12 cm with round, dark parr marks |
| Longnose gar, *Lepisosteus osseus* | Swamps, rivers and lakes of temperate climates, from 2 m of depth | 40–150 cm, rarely to 200, mostly around 80; young from 8 | Alone; hangs still in open water for minutes at a time, day and night. Hunts fish up to 25 % of its own length. Below 25 cm with a broad dark band along the side |
| Golden shiner, *Notemigonus crysoleucas* | Lakes, ponds, swamps and rivers of temperate climates | 5–25 cm, rarely to 32, mostly around 12 | Shoals of 8–20 in open water by day; rests at night |
| Neon tetra, *Paracheirodon innesi* | Rivers, swamps, lakes and ponds of warm climates, such as jungles | 2–4 cm, mostly around 3 | Shoals of 8–24 in open water by day; rests at night |
| Freshwater angelfish, *Pterophyllum scalare* | Swamps, lakes, ponds and rivers of warm climates | 5–15 cm, mostly around 10 | Groups of 2–5 in open water by day; rests at night |
| Red-bellied piranha, *Pygocentrus nattereri* | Rivers, lakes, ponds and swamps of warm climates | 10–35 cm, rarely to 50, mostly around 20; young from 3 | Shoals of 6–12 in open water, day and night. Each hunts for itself, fish of 20 to 30 % of its own length. Harmless to players. Below 8 cm silver with black spots |
| Tambaqui, *Colossoma macropomum* | Swamps, lakes and rivers of warm climates | 25–100 cm, rarely to 108, mostly around 60 | Alone in open water, day and night |
| Redtail catfish, *Phractocephalus hemioliopterus* | Rivers, lakes and swamps of warm climates | 25–130 cm, rarely to 135, mostly around 60 | Alone; stays in one place near the bottom for minutes at a time, day and night. Hunts fish up to 40 % of its own length |
| Arapaima, *Arapaima gigas* | Lakes, swamps and rivers of warm climates, from 3 m of depth | 80–250 cm, rarely to 307, mostly around 160 | Alone in open water, day and night. Comes up for air about every five minutes. Hunts fish up to 30 % of its own length |
| Atlantic mackerel, *Scomber scombrus* | Coasts and seas of cold and temperate oceans, also deep ones | 15–50 cm, rarely to 60, mostly around 30 | Shoals of 8–24 in open water, never at rest |
| Atlantic herring, *Clupea harengus* | Coasts and seas of cold and temperate oceans, also deep ones | 10–38 cm, rarely to 45, mostly around 24 | Shoals of 10–24 in open water, day and night |
| Haddock, *Melanogrammus aeglefinus* | Seas of cold and temperate oceans, from 12 m of depth | 18–75 cm, rarely to 112, mostly around 37 | Groups of 3–8 near the bottom, day and night |
| Cuckoo wrasse, *Labrus mixtus* | Coasts and shallow seas of temperate oceans | 10–38 cm, rarely to 40, mostly around 22 | Alone or in pairs near the bottom by day; from 26 cm males in blue and orange; rests at night |
| European seabass, *Dicentrarchus labrax* | Coasts and shallow seas of temperate and lukewarm oceans | 18–90 cm, rarely to 103, mostly around 45 | Small groups, alone from 50 cm; day and night. Hunts fish up to 40 % of its own length |
| Pollack, *Pollachius pollachius* | Coasts and seas of cold and temperate oceans, from 5 m of depth | 20–110 cm, rarely to 130, mostly around 55 | Small groups, alone from 60 cm; rests at night. Hunts fish up to 40 % of its own length |
| Sea goldie, *Pseudanthias squamipinnis* | Coasts and shallow seas of warm oceans, from 3 m of depth | 4–15 cm, mostly around 7 | Shoals of 10–24 in open water by day; from 9.5 cm males in violet pink; rests at night. The coral hind's natural prey |
| Powder blue tang, *Acanthurus leucosternon* | Coasts and shallow seas of warm oceans | 8–23 cm, mostly around 19 | Alone or in groups of up to 8 near the bottom by day; rests at night |
| Common bluestripe snapper, *Lutjanus kasmira* | Coasts and shallow seas of lukewarm and warm oceans, from 3 m of depth | 10–40 cm, mostly around 25 | Shoals of 6–16 near the bottom, day and night |
| Oriental sweetlips, *Plectorhinchus vittatus* | Coasts and shallow seas of warm oceans, from 3 m of depth | 25–72 cm, mostly around 40; young from 5 | Alone or in groups of up to 5; stays in one place near the bottom for minutes at a time, day and night. Below 15 cm dark with pale blotches |
| Coral hind, *Cephalopholis miniata* | Coasts and shallow seas of warm oceans, from 3 m of depth | 12–45 cm, rarely to 50, mostly around 27; young from 4 | Alone; stays in one place for minutes at a time; rests at night. Hunts fish up to 40 % of its own length. Below 12 cm plain orange |
| Dash-and-dot goatfish, *Parupeneus barberinus* | Coasts and shallow seas of warm oceans | 12–60 cm, mostly around 30 | Groups of up to 4 near the bottom by day, alone from 45 cm; rests at night |
| Garibaldi, *Hypsypops rubicundus* | Coasts and shallow seas of temperate oceans | 15–36 cm, rarely to 38, mostly around 24; young from 4 | Alone; never leaves its home on the bottom, a coral if there is one within 8 blocks; rests at night. Below 15 cm marked in bright blue |
| California sheephead, *Bodianus pulcher* | Coasts and shallow seas of temperate oceans, from 3 m of depth | 18–85 cm, rarely to 91, mostly around 36; young from 4 | Alone or in twos and threes near the bottom by day; from 45 cm males in black and red, alone; rests at night. Below 10 cm orange with a white stripe and black spots |
| Copper rockfish, *Sebastes caurinus* | Coasts and seas of cold and temperate oceans, also deep ones, from 5 m of depth | 15–58 cm, mostly around 33 | Alone; stays in one place near the bottom for minutes at a time, day and night. Its spines are mildly venomous |
| Lingcod, *Ophiodon elongatus* | Coasts and seas of cold and temperate oceans, also deep ones, from 5 m of depth | 30–140 cm, rarely to 152, mostly around 70 | Alone; lies on the bottom day and night, and lets divers come very near. Strikes at fish up to 45 % of its own length that come within 2.5 blocks |
| Yellowfin tuna, *Thunnus albacares* | Seas of lukewarm and warm oceans, also deep ones, from 10 m of depth | 45–190 cm, rarely to 239, mostly around 110 | Schools of 4–7 in open water, never at rest. Hunts fish up to 25 % of its own length, and stays with its school |
| Ayu, *Plecoglossus altivelis* | Rivers, sometimes lakes and ponds, of temperate climates | 8–30 cm, mostly around 18 | Shoals of 4–10 near the bottom by day, alone from 21 cm; rests at night |
| Pond loach, *Misgurnus anguillicaudatus* | Lakes, ponds, swamps and rivers of cold and temperate climates | 8–28 cm, mostly around 14 | Alone; lies on the bottom day and night. Comes up for air about every four minutes |
| Amur carp, *Cyprinus rubrofuscus* | Lakes, ponds, swamps and rivers of cold and temperate climates, from 2 m of depth | 15–80 cm, mostly around 42 | Groups of 2–5 near the bottom, day and night |
| Chinese perch, *Siniperca chuatsi* | Rivers, lakes, ponds and swamps of cold to warm climates, from 2 m of depth | 15–70 cm, mostly around 35 | Alone; stays in one place near the bottom for minutes at a time, day and night. Hunts fish up to 40 % of its own length |
| Zebrafish, *Danio rerio* | Lakes, ponds, swamps and rivers of warm climates, such as jungles | 2–5 cm, mostly around 3 | Shoals of 8–20 in open water by day; rests at night |
| Golden mahseer, *Tor putitora* | Rivers, sometimes lakes, of warm climates, from 2 m of depth | 25–150 cm, rarely to 275, mostly around 65 | Groups of 2–4 in open water, alone from 100 cm; day and night |
| Brown trout, *Salmo trutta* | Rivers, lakes and ponds of cold and mild climates | 12–70 cm, rarely to 140, mostly around 25; young from 5 | Alone; stays in one place for minutes at a time, by day and by night. Below 12 cm with dark parr marks |
| Gudgeon, *Gobio gobio* | Rivers, lakes and ponds of cold and temperate climates | 6–19 cm, rarely to 21, mostly around 12 | Groups of 4–8 near the bottom by day; rests at night |
| Tench, *Tinca tinca* | Lakes, ponds, swamps and slow rivers of temperate climates | 15–65 cm, rarely to 70, mostly around 32 | Alone or in twos and threes near the bottom at night; rests by day |
| Common bream, *Abramis brama* | Lakes and rivers of cold and temperate climates, from 2 m of depth | 15–75 cm, rarely to 82, mostly around 38 | Groups of 4–7 near the bottom, by day and by night |
| Zander, *Sander lucioperca* | Lakes and rivers of cold and temperate climates, from 3 m of depth | 20–110 cm, mostly around 50 | Alone near the bottom, by day and by night. Hunts fish up to 40 % of its own length |
| Wels catfish, *Silurus glanis* | Rivers, lakes and swamps of temperate climates, from 3 m of depth | 40–250 cm, rarely to 292, mostly around 110 | Alone; lies in wait near the bottom at night, rests by day. Hunts fish up to 30 % of its own length |
| Nile tilapia, *Oreochromis niloticus* | Lakes, ponds, rivers and swamps of hot climates, such as savannas and deserts | 8–60 cm, mostly around 24 | Shoals of 5–14 in open water by day; from 32 cm males flushed with red; rests at night |
| African tigerfish, *Hydrocynus vittatus* | Rivers and lakes of hot climates, from 2 m of depth | 15–105 cm, mostly around 42 | Schools of 3–7 in open water by day, alone from 70 cm; rests at night. Hunts fish up to 40 % of its own length |
| Nile perch, *Lates niloticus* | Large rivers and lakes of hot climates, from 3 m of depth | 25–200 cm, mostly around 80 | Alone near the bottom, day and night. Hunts fish up to 30 % of its own length |
| African sharptooth catfish, *Clarias gariepinus* | Lakes, ponds, swamps and rivers of hot climates | 20–170 cm, mostly around 65 | Alone near the bottom at night; rests by day. Comes up for air about every four minutes |
| African jewelfish, *Rubricatochromis letourneuxi* | Lakes, ponds, swamps and rivers of hot climates | 3–14 cm, mostly around 7.5 | Groups of 2–5 near the bottom by day; rests at night |
| Elephantnose fish, *Gnathonemus petersii* | Rivers, swamps and lakes of hot climates, from 2 m of depth | 8–36 cm, mostly around 20 | Groups of 2–5 near the bottom at night; rests by day |
| Red Sea clownfish, *Amphiprion bicinctus* | Coasts and shallow seas of warm oceans | 5–14 cm, mostly around 10 | Groups of 2–4 that never leave their home, a coral if there is one within 8 blocks; rests at night |
| Bluecheek butterflyfish, *Chaetodon semilarvatus* | Coasts and shallow seas of warm oceans, from 3 m of depth | 8–23 cm, mostly around 16 | Groups of 2–4 near the bottom, day and night |
| Sohal surgeonfish, *Acanthurus sohal* | Coasts and shallow seas of warm oceans | 12–40 cm, mostly around 25 | Alone; never leaves its patch of reef; rests at night |
| Red Sea Picasso triggerfish, *Rhinecanthus assasi* | Coasts and shallow seas of warm oceans | 10–30 cm, mostly around 20 | Alone near the bottom by day; rests at night |
| Klunzinger's wrasse, *Thalassoma rueppellii* | Coasts and shallow seas of warm oceans | 5–20 cm, mostly around 12 | Groups of 2–5 near the bottom by day; rests at night |
| Indian Ocean crocodilefish, *Papilloculiceps longiceps* | Coasts and shallow seas of warm oceans | 20–70 cm, mostly around 50 | Alone; lies on the bottom day and night, and lets divers come very near. Strikes at fish up to 30 % of its own length that come within 2.5 blocks |
| European plaice, *Pleuronectes platessa* | Coasts and seas of cold and temperate oceans | 12–70 cm, rarely to 100, mostly around 35 | Alone; a flatfish that lies on the bottom, day and night |
| Small-spotted catshark, *Scyliorhinus canicula* | Coasts and seas of temperate and lukewarm oceans, from 5 m of depth | 20–90 cm, rarely to 100, mostly around 55 | Alone near the bottom at night; rests by day |
| Atlantic wolffish, *Anarhichas lupus* | Seas of cold and temperate oceans, from 8 m of depth | 25–125 cm, rarely to 150, mostly around 70 | Alone; lies on the bottom, day and night |
| Garfish, *Belone belone* | Coasts and seas of temperate and lukewarm oceans | 25–90 cm, rarely to 104, mostly around 50 | Groups of 2–4 near the surface by day; rests at night. Hunts fish up to 30 % of its own length |
| Lumpfish, *Cyclopterus lumpus* | Coasts and seas of cold and temperate oceans | 22–50 cm, rarely to 61, mostly around 34; young from 3 | Alone; sits on the bottom, day and night; below 33 cm males in orange-red. Below 10 cm yellow |
| Lesser sand eel, *Ammodytes tobianus* | Coasts and shallow seas of cold and temperate oceans | 8–20 cm, mostly around 14 | Shoals of 10–24 by day; lies on the bottom at night |
| Murray cod, *Maccullochella peelii* | Rivers and lakes in temperate climate | 25–140 cm, rarely to 180, mostly around 65 | Alone near the bottom, day and night; waits for fish up to 35 % of its own length |
| Golden perch, *Macquaria ambigua* | Rivers, lakes and swamps from temperate climate to deserts | 15–65 cm, rarely to 76, mostly around 42 | Alone or up to 3 near the bottom, day and night; from 50 cm alone |
| Murray River rainbowfish, *Melanotaenia fluviatilis* | Rivers, lakes, ponds and swamps in temperate climate | 4–13 cm, mostly around 8 | Shoals of 8–20 by day; rests at night; from 8.5 cm males with red-flecked fins |
| Australian lungfish, *Neoceratodus forsteri* | Rivers and lakes from temperate climate to jungles | 60–140 cm, rarely to 170, mostly around 100 | Alone near the bottom at night; rests by day. Comes up for air every ten minutes |
| Eel-tailed catfish, *Tandanus tandanus* | Lakes, ponds, rivers and swamps from temperate climate to jungles | 15–70 cm, rarely to 90, mostly around 45 | Alone near the bottom at night; rests by day. Its spines are venomous |
| Barramundi, *Lates calcarifer* | Rivers, lakes and swamps of jungles, savannas and deserts, and warm coasts | 25–140 cm, rarely to 180, mostly around 80; young from 6 | Alone near the bottom, day and night; waits for fish up to 50 % of its own length. Below 10 cm dark, with a white stripe on the head |
| Brook trout, *Salvelinus fontinalis* | Rivers, lakes and ponds of cold climates | 10–60 cm, rarely to 86, mostly around 25; young from 4 | Alone; stays in one place for minutes at a time by day, rests at night. Below 10 cm with broad, dark parr marks |
| Topmouth gudgeon, *Pseudorasbora parva* | Lakes, ponds, swamps and rivers of cold to warm climates | 3–12 cm, rarely to 12.5, mostly around 7 | Shoals of 8–16 in open water by day; rests at night. From 8.5 cm all are dark males |
| Lake Constance whitefish, *Coregonus wartmanni* | Lakes of cold and mild climates, from 4 m of depth | 15–50 cm, mostly around 35 | Shoals of 5–10 in open water, day and night |
| European chub, *Squalius cephalus* | Rivers, sometimes lakes, of cold and temperate climates | 12–65 cm, mostly around 35 | Groups of 2–4 in open water, alone from 35 cm; day and night |
| Common dace, *Leuciscus leuciscus* | Rivers of cold and temperate climates | 8–30 cm, rarely to 40, mostly around 20 | Shoals of 6–14 in open water by day; rests at night |
| Ruffe, *Gymnocephalus cernua* | Lakes and rivers of cold and temperate climates, from 2 m of depth | 5–25 cm, rarely to 29, mostly around 12 | Groups of 3–6 near the bottom, day and night |
| Common rudd, *Scardinius erythrophthalmus* | Lakes, ponds, swamps and slow rivers of cold and temperate climates | 8–45 cm, rarely to 61.7, mostly around 20 | Shoals of 5–12 in open water by day; rests at night |
| Lake char, *Salvelinus umbla* | Lakes of cold climates, from 4 m of depth | 12–70 cm, mostly around 30 | Groups of 2–5 near the bottom, alone from 45 cm; day and night |
| Humphead wrasse, *Cheilinus undulatus* | Coasts and shallow seas of warm oceans, from 5 m of depth | 40–200 cm, rarely to 229, mostly around 90; young from 8 | Alone near the bottom by day; rests at night. Below 25 cm pale with dark dashes |
| Giant trevally, *Caranx ignobilis* | Coasts and shallow seas of warm oceans, from 5 m of depth | 40–140 cm, rarely to 170, mostly around 90 | In open water by day and by night, small ones in schools, alone from 60 cm; from 100 cm nearly black males. Hunts fish up to 35 % of its own length |
| Long-spine porcupinefish, *Diodon holocanthus* | Coasts and shallow seas of warm oceans | 9–35 cm, rarely to 50, mostly around 19 | Alone near the bottom at night; rests by day. Swells into a ball of spines when frightened |
| Ribbon eel, *Rhinomuraena quaesita* | Coasts and shallow seas of warm oceans | 65–120 cm, rarely to 130, mostly around 93; young from 35 | Alone; looks out of its burrow in the sand by day; below 94 cm blue males, above it yellow females. Below 65 cm black |
| Mahi-mahi, *Coryphaena hippurus* | Open and deep seas of lukewarm and warm oceans, from 8 m of depth | 45–160 cm, rarely to 210, mostly around 95 | Schools of 3–6 near the surface, day and night; from 105 cm males with a high forehead. Hunts fish up to 30 % of its own length |
| Spotted garden eel, *Heteroconger hassi* | Coasts and shallow seas of warm oceans, from 3 m of depth | 18–40 cm, mostly around 33 | Colonies of 7–14 that stand in their burrows in the sand by day and withdraw from anyone who comes near |
| Guppy, *Poecilia reticulata* | Lakes, ponds, rivers and swamps of warm climates, such as jungles | 2–6 cm, mostly around 3 | Shoals of 6–16 near the surface by day; below 3.2 cm males in bright colours; rests at night |
| Bronze corydoras, *Corydoras aeneus* | Lakes, ponds, swamps and rivers of warm climates | 3–7.5 cm, mostly around 6 | Schools of 5–12 near the bottom at night; rests by day. Comes up for air about every four minutes |
| Blue discus, *Symphysodon aequifasciatus* | Lakes, swamps and rivers of warm climates, from 2 m of depth | 5–13.7 cm, mostly around 12 | Groups of 3–7 in open water by day; rests at night |
| Siamese fighting fish, *Betta splendens* | Swamps, lakes, ponds and rivers of warm climates | 2.5–7 cm, mostly around 5 | Alone; hovers near the surface for minutes at a time by day; from 5.1 cm males in red and blue-green; rests at night. Comes up for air about every two minutes |
| Tiger barb, *Puntigrus tetrazona* | Rivers, lakes, ponds and swamps of warm climates, such as jungles | 2.5–7 cm, mostly around 5 | Shoals of 8–18 in open water by day; rests at night |
| Harlequin rasbora, *Trigonostigma heteromorpha* | Swamps, rivers, lakes and ponds of warm climates, such as jungles | 2–5 cm, mostly around 3.5 | Shoals of 8–20 in open water by day; rests at night |
| Clown loach, *Chromobotia macracanthus* | Rivers, swamps and lakes of warm climates, from 2 m of depth | 6–30.5 cm, mostly around 18 | Groups of 3–8 near the bottom, day and night |
| Dwarf gourami, *Trichogaster lalius* | Swamps, lakes, ponds and rivers of warm climates | 3–9.5 cm, mostly around 6 | Alone or in twos and threes by day; from 6.3 cm males in red and blue stripes; rests at night. Comes up for air about every three minutes |
| Goldfish, *Carassius auratus* | Lakes, ponds, swamps and slow rivers of cold and temperate climates | 6–35 cm, rarely to 48, mostly around 14 | Groups of 3–8 in open water by day; rests at night; one in a hundred is golden |
| Antarctic silverfish, *Pleuragramma antarctica* | Coasts and seas of icy and cold oceans, also deep ones | 8–25 cm, rarely to 26.6, mostly around 15 | Shoals of 10–24 in open water, day and night |
| Antarctic toothfish, *Dissostichus mawsoni* | Seas of icy and cold oceans, also deep ones, from 8 m of depth | 40–180 cm, rarely to 200, mostly around 115 | Alone near the bottom, day and night. Hunts fish up to 35 % of its own length |
| Blackfin icefish, *Chaenocephalus aceratus* | Coasts and seas of icy and cold oceans, also deep ones, from 4 m of depth | 20–70 cm, rarely to 72, mostly around 48 | Alone; lies on the bottom day and night. Strikes at fish up to 45 % of its own length that come within 2.5 blocks |
| Emerald rockcod, *Trematomus bernacchii* | Coasts and seas of icy and cold oceans, also deep ones | 10–35 cm, mostly around 23 | Alone; lies on the bottom, day and night |
| Polar cod, *Boreogadus saida* | Coasts and seas of icy and cold oceans, also deep ones | 8–35 cm, rarely to 40, mostly around 19 | Shoals of 8–20 in open water, day and night |
| Greenland shark, *Somniosus microcephalus* | Seas of icy and cold oceans, mostly deep ones, from 10 m of depth | 150–500 cm, rarely to 640, mostly around 300 | Alone near the bottom, day and night; the slowest fish of its size. Hunts fish up to 30 % of its own length |
| Shorthorn sculpin, *Myoxocephalus scorpius* | Coasts and seas of icy to temperate oceans, also deep ones | 12–40 cm, rarely to 60, mostly around 23 | Alone; lies on the bottom, day and night; below 21 cm males with a red belly |
| Atlantic cod, *Gadus morhua* | Coasts and seas of icy to temperate oceans, also deep ones, from 4 m of depth | 20–130 cm, rarely to 200, mostly around 65 | Groups of 2–4 near the bottom, day and night. Hunts fish up to 40 % of its own length |
| Japanese horse mackerel, *Trachurus japonicus* | Coasts and seas of temperate oceans, also deep ones | 9–40 cm, rarely to 50, mostly around 22 | Shoals of 8–20 in open water, day and night |
| Red seabream, *Pagrus major* | Coasts and seas of temperate oceans, also deep ones, from 4 m of depth | 12–75 cm, rarely to 100, mostly around 36 | Groups of 2–6 near the bottom by day, alone from 50 cm; rests at night |
| Japanese amberjack, *Seriola quinqueradiata* | Coasts and seas of temperate oceans, also deep ones, from 5 m of depth | 35–120 cm, rarely to 150, mostly around 80 | Schools of 2–5 in open water by day; rests at night. Hunts fish up to 35 % of its own length |
| Asian sheepshead wrasse or kobudai, *Bodianus reticulatus* | Coasts and shallow seas of temperate oceans, from 4 m of depth | 20–80 cm, rarely to 100, mostly around 48; young from 6 | Alone or in twos and threes near the bottom by day; from 52 cm males with a bulging forehead, alone; rests at night. Below 20 cm red with a white stripe |
| Tiger pufferfish, *Takifugu rubripes* | Coasts and shallow seas of temperate oceans | 10–65 cm, rarely to 80, mostly around 38 | Small ones in groups of up to 3, alone from 30 cm; near the bottom by day, rests at night. Swells up in fright |
| Pacific sardine, *Sardinops sagax* | Coasts and seas of temperate oceans, also deep ones | 9–30 cm, rarely to 39.5, mostly around 20 | Shoals of 10–24 in open water, day and night |
| Old wife, *Enoplosus armatus* | Coasts and shallow seas of temperate oceans | 6–25 cm, mostly around 17 | Groups of 2–10 near the bottom by day; rests at night |
| Eastern blue groper, *Achoerodus viridis* | Coasts and shallow seas of temperate oceans | 15–83 cm, mostly around 45 | Alone or in groups of up to 4 near the bottom by day; from 52.6 cm blue males, alone; rests at night |
| Port Jackson shark, *Heterodontus portusjacksoni* | Coasts and seas of temperate oceans, also deep ones, from 4 m of depth | 25–140 cm, rarely to 165, mostly around 105 | Alone near the bottom at night; rests by day |
| Australian salmon or kahawai, *Arripis trutta* | Coasts and seas of cold and temperate oceans, also deep ones | 18–75 cm, rarely to 89, mostly around 47 | Schools of 3–8 in open water by day; rests at night. Hunts fish up to 35 % of its own length |
| Spotted lanternfish, *Myctophum punctatum* | Deep seas of the North Atlantic and the Mediterranean, from 20 m of depth | 3–10 cm, rarely to 11, mostly around 7 | Shoals of 8–20, deep by day, near the surface at night; its light organs glow |
| Sloane's viperfish, *Chauliodus sloani* | Deep temperate and warm seas and the Mediterranean, from 20 m of depth | 8–32 cm, rarely to 35, mostly around 21 | Alone, hangs still in the dark, day and night; hunts lanternfish; its light organs glow |
| Humpback anglerfish, *Melanocetus johnsonii* | Deep temperate and warm seas, from 20 m of depth | Females 3–18 cm, mostly around 9; males 2–3 | Alone, hangs still in the dark, day and night; hunts fish; the lure of the female glows |
| Gulper eel or pelican eel, *Eurypharynx pelecanoides* | Deep temperate and warm seas, from 20 m of depth | 20–80 cm, rarely to 100, mostly around 55 | Alone, day and night; opens its huge mouth for small fish; the tip of its tail glows |
| Tripodfish, *Bathypterois grallator* | Floor of deep temperate and warm seas, from 20 m of depth | 12–40 cm, rarely to 43, mostly around 30 | Alone, stands on three long fin rays, day and night |
| Abyssal grenadier, *Coryphaenoides armatus* | Floor of deep seas except polar ones, from 20 m of depth | 20–85 cm, rarely to 102, mostly around 50 | Alone or in twos near the bottom, day and night |
| Sockeye salmon, *Oncorhynchus nerka* | Rivers and still waters of icy to temperate land | 35–84 cm, mostly around 56 | Schools of 4–8 in open water, day and night; from 58 cm males with a hump and a hooked jaw |
| Bull trout, *Salvelinus confluentus* | Rivers and still waters of icy and cold land, from 2 m of depth | 20–80 cm, rarely to 103, mostly around 50 | Alone near the bottom, mostly at night. Hunts fish up to half its own length |
| White sturgeon, *Acipenser transmontanus* | Rivers and still waters of cold to temperate land, from 3 m of depth | 60–280 cm, rarely to 376, mostly around 160 | Alone or in pairs near the bottom, day and night |
| Siberian taimen, *Hucho taimen* | Rivers and still waters of icy and cold land, from 2 m of depth | 40–150 cm, rarely to 200, mostly around 90 | Alone in open water, day and night. Hunts fish up to 40 % of its own length |
| Arctic grayling, *Thymallus arcticus* | Rivers and still waters of icy and cold land | 15–55 cm, rarely to 76, mostly around 33 | Schools of 4–10 in open water by day; from 36 cm males with a taller dorsal fin; rests at night |
| Siberian sturgeon, *Acipenser baerii* | Rivers and still waters of icy and cold land, from 2 m of depth | 40–150 cm, rarely to 200, mostly around 90 | Alone or in groups of up to 3 near the bottom, day and night |
| Redside shiner, *Richardsonius balteatus* | Still waters, rivers and swamps of cold and temperate land | 4–14 cm, rarely to 18, mostly around 8 | Schools of 8–18 in open water by day; from 9 cm males with a red side; rests at night |
| Electric yellow cichlid, *Labidochromis caeruleus* | Still waters of warm to hot land, from 2 m of depth | 4–8 cm, mostly around 7 | Groups of 2–5 near the bottom by day; rests at night |
| Zebra mbuna, *Maylandia zebra* | Still waters of warm to hot land, from 2 m of depth | 4–11 cm, mostly around 9 | Groups of 5–12 near the bottom by day; from 9.3 cm blue males with black bars; rests at night |
| Venustus or giraffe cichlid, *Nimbochromis venustus* | Still waters of warm to hot land, from 2 m of depth | 9–25 cm, mostly around 18 | Alone near the bottom by day, lies in wait; from 19 cm blue and golden males; rests at night. Hunts fish up to 35 % of its own length |
| Frontosa cichlid, *Cyphotilapia frontosa* | Still waters of warm to hot land, from 3 m of depth | 10–33 cm, mostly around 24 | Groups of 3–7 near the bottom by day; rests at night |
| Shore crab, *Carcinus maenas* | Coasts and, more rarely, seas of cold and temperate oceans | Shell 2–7.7 cm wide, mostly around 5 | Alone; walks sideways over the bottom, and ashore for some minutes at night or in the rain. Runs from danger and raises its claws if it cannot get away. Food for octopuses and many fish |
| Veiled anglemouth, *Cyclothone microdon* | The depths of deep oceans of all climates but the frozen | 3–7.6 cm, mostly around 4.5 | Groups of 8–20 that stay in the dark, day and night |
| Peruvian anchoveta, *Engraulis ringens* | Coasts and seas of temperate oceans | 6–18 cm, rarely to 20, mostly around 14 | Schools of 10–24 near the surface, day and night |
| Alaska pollock, *Gadus chalcogrammus* | Coasts and seas of frozen and cold oceans | 18–75 cm, rarely to 91, mostly around 45 | Schools of 4–8 in open water, day and night |
| Skipjack tuna, *Katsuwonus pelamis* | Seas and deep seas of lukewarm and warm oceans | 32–95 cm, rarely to 110, mostly around 60 | Schools of 4–8 near the surface that never stop swimming. Hunts fish up to 25 % of its own length |
| Flathead grey mullet, *Mugil cephalus* | Coasts of temperate to warm oceans, fewer in rivers and swamps | 15–80 cm, rarely to 100, mostly around 45 | Schools of 4–8 near the bottom by day; rests at night |
| Largehead hairtail, *Trichiurus lepturus* | Seas of temperate to warm oceans, fewer at the coast | 35–180 cm, rarely to 234, mostly around 85 | Groups of 2–4 in open water, day and night; hovers with its head up. Hunts fish up to 30 % of its own length |
| Three-spined stickleback, *Gasterosteus aculeatus* | Rivers, lakes, ponds and swamps of frozen to temperate climates, and coasts there | 3–8 cm, rarely to 11, mostly around 5 | Shoals of 5–14 by day; below 5.2 cm males with a red breast and blue eyes; rests at night |
| Western mosquitofish, *Gambusia affinis* | Lakes, ponds, swamps and slow rivers of temperate and warm climates | 2–7 cm, mostly around 3.4 | Shoals of 5–14 near the surface by day; below 3.4 cm slender males; rests at night |
| Grass carp, *Ctenopharyngodon idella* | Lakes, ponds, large rivers and swamps of temperate climates | 20–115 cm, rarely to 150, mostly around 65 | Groups of 2–5, day and night |
| Silver carp, *Hypophthalmichthys molitrix* | Large rivers, lakes and ponds of temperate climates | 18–100 cm, rarely to 120, mostly around 58 | Schools of 3–6 near the surface, day and night |
| Common bleak, *Alburnus alburnus* | Lakes, ponds and rivers of cold and temperate climates | 5–20 cm, rarely to 25, mostly around 13 | Shoals of 8–20 near the surface by day; rests at night |
| Loggerhead turtle, *Caretta caretta* | Warm and temperate seas and coasts | Shell 45–105 cm, mostly around 80 | Alone; grazes the bottom for crabs and shellfish, sleeps on it at night and comes up for air every three minutes, less often at rest. Crawls back to the water when stranded. Drops nothing and does not take a bait |
| Grey reef shark, *Carcharhinus amblyrhynchos* | Warm seas and coasts of the Red Sea, the Indian and the Pacific Ocean | 60–190 cm, rarely to 255, mostly around 140 | Small groups; hunts fish, octopuses and crabs. Arches its back at a diver who rushes at it or corners it, and bites once if that does not help |
| Moon jellyfish, *Aurelia aurita* | Coasts and seas of the cold and temperate Atlantic | 5–40 cm wide, mostly around 20 | In swarms near the surface; harmless |
| Mauve stinger, *Pelagia noctiluca* | Temperate to lukewarm Atlantic and Mediterranean, above all the open sea | 3–12 cm wide, mostly around 6 | In swarms, deeper by day and near the surface at night; its sting hurts and poisons |
| Barrel jellyfish, *Rhizostoma pulmo* | Coasts and seas of the temperate to lukewarm eastern Atlantic and Mediterranean | 15–60 cm wide, rarely to 90, mostly around 40 | In ones to threes near the surface; stings like a nettle |
| Fried egg jellyfish, *Cotylorhiza tuberculata* | Coasts and seas of the lukewarm Mediterranean | 6–35 cm wide, rarely to 40, mostly around 17 | In small groups near the surface; harmless |
| Compass jellyfish, *Chrysaora hysoscella* | Coasts and seas of the temperate to lukewarm eastern Atlantic and Mediterranean | 6–30 cm wide, mostly around 18 | In ones to threes near the surface; its sting hurts and poisons |
| Lion's mane jellyfish, *Cyanea capillata* | Icy to temperate seas of the north | 15–100 cm wide, rarely to 210, mostly around 45 | Alone near the surface; its long tentacles poison, weaken and daze |
| Australian box jellyfish, *Chironex fleckeri* | Shallow coasts of the warm Indo-Pacific | 6–30 cm wide, rarely to 35, mostly around 16 | Alone, by day; its sting can kill |
| Portuguese man o' war, *Physalia physalis* | The surface of temperate to warm oceans, above all far out | Float of 6–30 cm, mostly around 18 | In small fleets that go with the wind; its long tentacles poison, weaken and daze |
| Gilthead seabream, *Sparus aurata* | Coasts and seas of temperate and lukewarm oceans, over sand and seagrass | 15–60 cm, rarely to 70, mostly around 32 | Alone or in groups of up to 5 near the bottom by day; rests at night |
| East Atlantic peacock wrasse, *Symphodus tinca* | Coasts and, more rarely, seas of lukewarm oceans | 8–38 cm, rarely to 44, mostly around 20 | Groups of up to 5 near the bottom by day; from 23 cm yellow-green males with red bands and blue fins; rests at night |
| Cardinalfish, *Apogon imberbis* | Coasts and seas of lukewarm oceans, from 4 m of depth | 4–13 cm, rarely to 15, mostly around 9 | Groups of 4–10 that hover near the bottom, day and night |
| Big-scale sand smelt, *Atherina boyeri* | Coasts and, more rarely, seas of lukewarm oceans | 3–13 cm, rarely to 20, mostly around 8 | Schools of 10–24 near the surface by day; rests at night |
| Black-faced blenny, *Tripterygion delaisi* | Coasts and seas of lukewarm oceans, on the bottom | 3–8.9 cm, mostly around 6 | Alone or in twos, lies on the bottom by day and by night; from 6.5 cm yellow males with a black head |
| Wide-eyed flounder, *Bothus podas* | Coasts and seas of lukewarm oceans, on the bottom | 6–28 cm, rarely to 45, mostly around 13 | Alone or in twos, lies on the bottom; from 15 cm males with eyes far apart and blue marks on the head |
| Sergeant major, *Abudefduf saxatilis* | Coasts and shallow seas of lukewarm and warm oceans | 5–20 cm, rarely to 22.9, mostly around 14 | Shoals of 6–18 in open water by day; rests at night |
| Great barracuda, *Sphyraena barracuda* | Coasts, shallow and deep seas of warm oceans, from 4 m of depth | 40–165 cm, rarely to 200, mostly around 105; young from 8 | Alone from 80 cm, small ones also in twos and threes, by day. Hunts fish up to 40 % of its own length. Below 30 cm brown and blotched |
| Atlantic tarpon, *Megalops atlanticus* | Coasts and shallow seas of lukewarm and warm oceans, from 4 m of depth | 50–200 cm, rarely to 250, mostly around 130 | Schools of 2–5 in open water, day and night. Comes up for air about every five minutes. Hunts fish up to 25 % of its own length |
| Queen angelfish, *Holacanthus ciliaris* | Coasts and shallow seas of warm oceans | 12–40 cm, rarely to 45, mostly around 28; young from 3 | Alone or in pairs near the bottom by day; rests at night. Below 8 cm dark with pale blue bars |
| Barberfish, *Johnrandallia nigrirostris* | Coasts and shallow seas of lukewarm and warm oceans | 6–20 cm, mostly around 14 | Shoals of 5–12 near the bottom by day; rests at night |
| Leopard grouper, *Mycteroperca rosacea* | Coasts and shallow seas of lukewarm and warm oceans | 18–75 cm, rarely to 86, mostly around 48 | Alone or in twos and threes near the bottom, at dusk and dawn. Hunts fish up to 35 % of its own length; one in a hundred is golden |
| Mexican hogfish, *Bodianus diplotaenia* | Coasts and shallow seas of lukewarm and warm oceans | 12–60 cm, rarely to 76, mostly around 33; young from 4 | Alone or in twos and threes near the bottom by day; from 36 cm males with a hump and long streamers, alone; rests at night. Below 12 cm yellow |
| Pacific herring, *Clupea pallasii* | Coasts, shallow and deep seas of cold and temperate oceans | 10–36 cm, rarely to 46, mostly around 24 | Shoals of 10–24 in open water, day and night |
| Pacific halibut, *Hippoglossus stenolepis* | Coasts, shallow and deep seas of cold and temperate oceans, from 6 m of depth | 30–190 cm, rarely to 267, mostly around 95 | Alone; lies on the bottom, day and night. Hunts fish up to 40 % of its own length |
| Blind cave tetra, *Astyanax mexicanus* | Caves below warm and hot land | 3–9 cm, mostly around 6 | Alone, always on the move, day and night |
| Northern cavefish, *Amblyopsis spelaea* | Caves below temperate land | 3.5–11 cm, mostly around 6.5 | Alone near the bottom, day and night |
| Congo blind barb, *Caecobarbus geertsii* | Caves below warm and hot land | 4–12 cm, mostly around 8 | Alone or up to 3 in open water, day and night |
| European cave loach, *Barbatula barbatula* | Caves below cold and temperate land | 4–8.5 cm, mostly around 7 | Alone on the bottom, day and night |
| Horned golden-line barbel, *Sinocyclocheilus rhinocerous* | Caves below temperate and warm land | 4–10 cm, mostly around 8 | Alone or up to 3 in open water, day and night |
| Pnar mahseer, *Neolissochilus pnar* | Caves below temperate and warm land | 14–41 cm, mostly around 30 | Groups of 2–4 in open water, day and night |
| Common galaxias or inanga, *Galaxias maculatus* | Lakes, ponds, rivers and swamps of cold and temperate climates | 4–14 cm, rarely to 19, mostly around 10 | Shoals of 8–20 in open water by day; rests at night |
| Creole perch, *Percichthys trucha* | Lakes, ponds and rivers of cold and temperate climates | 9–40 cm, rarely to 43.2, mostly around 29 | Small groups of up to 3 near the bottom, day and night; alone from 30 cm. Hunts fish up to 35 % of its own length |
| Trahira or wolf fish, *Hoplias malabaricus* | Lakes, ponds, swamps and rivers of temperate and warm climates, savannas and deserts | 10–50 cm, rarely to 65, mostly around 30 | Alone near the bottom at night; waits for fish up to 50 % of its own length; rests by day |
| Golden dorado, *Salminus brasiliensis* | Rivers, now and then lakes, of temperate and warm climates, savannas and deserts | 18–90 cm, rarely to 100, mostly around 58 | Small groups of up to 4 in open water by day; alone from 60 cm; rests at night. Hunts fish up to 45 % of its own length |
| Bloodfin tetra, *Aphyocharax anisitsi* | Lakes, ponds, rivers and swamps of temperate and warm climates, savannas and deserts | 2–5.5 cm, mostly around 4.5 | Shoals of 8–20 in open water by day; rests at night |
| Short-finned eel, *Anguilla australis* | Lakes, ponds, swamps and slow rivers of cold and temperate climates | 20–100 cm, rarely to 130, mostly around 55 | Alone near the bottom at night; rests by day. Hunts fish up to 25 % of its own length |
| Eastern rainbowfish, *Melanotaenia splendida* | Lakes, ponds, rivers and swamps of warm climates, savannas and deserts | 3.5–14 cm, mostly around 9 | Shoals of 8–20 near the surface by day; from 9.5 cm males in full colour; rests at night |
| Desert pupfish, *Cyprinodon macularius* | Ponds, lakes, swamps and rivers of warm climates, savannas and deserts | 1.5–7.2 cm, mostly around 4.5 | Groups of 6–16 near the bottom by day; from 4.6 cm males blue with a yellow tail; rests at night |
| Colorado pikeminnow, *Ptychocheilus lucius* | Rivers, now and then lakes and swamps, of temperate climates, savannas and deserts | 20–100 cm, rarely to 180, mostly around 62 | Alone near the bottom, day and night. Hunts fish up to 35 % of its own length |
| Razorback sucker, *Xyrauchen texanus* | Rivers and lakes of temperate climates, savannas and deserts | 18–75 cm, rarely to 91, mostly around 48 | Groups of 2–5 near the bottom, day and night; from 49 cm males black and orange |
| Goliath tigerfish, *Hydrocynus goliath* | Rivers, lakes and swamps of warm climates, from 3 m of depth | 30–120 cm, rarely to 133, mostly around 85 | Alone from 60 cm, small ones in twos and threes, in open water by day; rests at night. Hunts fish up to 50 % of its own length |
| Largemouth yellowfish, *Labeobarbus kimberleyensis* | Rivers and lakes, now and then swamps, of temperate climates | 16–75 cm, rarely to 82.5, mostly around 50 | Alone from 45 cm, small ones in twos and threes, in open water by day; rests at night. Hunts fish up to 30 % of its own length |
| Vundu, *Heterobranchus longifilis* | Rivers and lakes of savannas and deserts, from 3 m of depth | 25–130 cm, rarely to 150, mostly around 85 | Alone near the bottom at night; rests by day. Hunts fish up to 30 % of its own length |
| Rosy barb, *Pethia conchonius* | Rivers, lakes, ponds and swamps of temperate and warm climates, savannas and deserts | 2.5–11 cm, rarely to 14, mostly around 7 | Shoals of 8–18 in open water by day; from 7.1 cm red males; rests at night |
| Goonch or giant devil catfish, *Bagarius bagarius* | Rivers, now and then lakes and swamps, of temperate and warm climates | 25–150 cm, rarely to 200, mostly around 85 | Alone; lies on the bottom, day and night. Hunts fish up to 40 % of its own length |
| Congo tetra, *Phenacogrammus interruptus* | Rivers, swamps, lakes and ponds of warm climates | 2.5–8 cm, mostly around 6 | Shoals of 8–20 in open water by day; from 6.2 cm males in full colour with long fins; rests at night |
| Upside-down catfish, *Synodontis nigriventris* | Rivers, swamps, lakes and ponds of warm climates | 3–9.6 cm, mostly around 7.5 | Groups of 3–8 near the bottom at night, belly up; rests by day |
| Chubbyhead barb, *Enteromius anoplus* | Rivers, lakes, ponds and swamps of temperate climates | 3.5–10 cm, rarely to 12, mostly around 7 | Shoals of 8–16 in open water by day; below 7 cm golden males; rests at night |
| Blue whale, *Balaenoptera musculus* | Open and deep sea of all climates, without the Mediterranean | 17–27 m, rarely to 29.9, mostly around 23.5 | Alone; comes up to blow, and swims with its mouth open |
| Sperm whale, *Physeter macrocephalus* | Deep sea of all climates, with the Mediterranean | 7.5–17 m, rarely to 18; males from 12.5 | Groups of three to five, old males alone; comes up to blow |
| Whale shark, *Rhincodon typus* | Warm open and deep sea, without the Mediterranean | 4–13 m, rarely to 18.8, mostly around 9 | Alone near the surface; swims with its mouth open |
| Great white shark, *Carcharodon carcharias* | Cold to lukewarm seas and coasts of all oceans | 150–550 cm, rarely to 602, mostly around 380 | Alone and rare; hunts fish and squid. Never stops swimming; may pass a diver to have a look, and lowers its fins at one who rushes at it |
| Tiger shark, *Galeocerdo cuvier* | Lukewarm and warm seas and coasts of all oceans, not the Mediterranean | 150–450 cm, rarely to 550, mostly around 320; young from 60 | Alone; hunts fish, crabs and squid. Never stops swimming; warns like the great white shark. Below 150 cm boldly blotched and striped |
| Great hammerhead, *Sphyrna mokarran* | Lukewarm and warm coasts and seas of all oceans, near the bottom | 150–460 cm, rarely to 610, mostly around 300 | Alone; hunts fish, crabs and squid. Never stops swimming, mostly rolled on its side; warns like the great white shark |
| Bull shark, *Carcharhinus leucas* | Warm coasts, and rivers of warm lands | 100–340 cm, rarely to 400, mostly around 225 | Alone; hunts fish and crabs near the bottom. Never stops swimming; warns like the great white shark |
| Blue shark, *Prionace glauca* | Open and deep seas, cold to lukewarm, of all oceans | 100–330 cm, rarely to 380, mostly around 220 | Alone or in loose twos and threes; hunts fish and squid. Never stops swimming; warns like the great white shark |
| Arabian killifish, *Aphaniops stoliczkanus* | Ponds, lakes, rivers and swamps of hot climates | 1.8–4.5 cm, mostly around 3.5 | Shoals of 6–16 in open water by day; from 3.7 cm males with a banded tail; rests at night |
| Mangar or pike barbel, *Luciobarbus esocinus* | Rivers, lakes, ponds and few swamps of hot climates | 40–150 cm, rarely to 230, mostly around 100 | Alone near the bottom; hunts fish |
| Medaka or Japanese rice fish, *Oryzias latipes* | Ponds, lakes, swamps and slow rivers of temperate and warm climates | 1.5–4 cm, mostly around 3 | Shoals of 8–20 near the surface by day; rests at night |
| Blotched snakehead, *Channa maculata* | Ponds, lakes, swamps and rivers of warm climates | 9–33 cm, mostly around 24 | Alone near the bottom; lies in wait for fish; breathes air |
| Sailfin molly, *Poecilia latipinna* | Swamps, ponds, lakes and rivers of warm and hot climates | 2–10 cm, rarely to 15, mostly around 5 | Shoals of 5–16 near the surface by day; from 5.5 cm males with a large sail; rests at night |
| Alligator gar, *Atractosteus spatula* | Rivers, swamps, lakes and ponds of warm and hot climates | 60–200 cm, rarely to 257, mostly around 150 | Alone in open water; lies in wait for fish |
| Marbled lungfish, *Protopterus aethiopicus* | Swamps, rivers, lakes and ponds of hot climates | 45–160 cm, rarely to 200, mostly around 115 | Alone near the bottom; hunts fish; breathes air |
| Capelin, *Mallotus villosus* | Cold and frozen oceans, coasts and deep sea | 7–20 cm, rarely to 25, mostly around 15 | Shoals of 8–24 in open water; from 16.5 cm dark males with ridged flanks |
| Pacific cod, *Gadus macrocephalus* | Cold and frozen oceans, coasts and deep sea | 22–100 cm, rarely to 119, mostly around 65 | Groups of 2–4 near the bottom; hunts fish |
| Skinnycheek lanternfish, *Benthosema pterotum* | Deep warm oceans | 2–7 cm, mostly around 4.5 | Shoals of 8–20, deep by day and higher at night; light organs along the belly |
| Common jack mackerel, *Trachurus declivis* | Cold and temperate oceans, coasts and deep sea | 12–47 cm, rarely to 64, mostly around 35 | Shoals of 8–20 in open water |
| French angelfish, *Pomacanthus paru* | Coasts and shallow seas of warm oceans | 12–41.1 cm, mostly around 28; young from 5 | In pairs near the bottom by day; rests at night. Below 12 cm black with yellow bars |
| Stoplight parrotfish, *Sparisoma viride* | Coasts and shallow seas of warm oceans | 12–50 cm, rarely to 64, mostly around 31; males from 33 | Small groups near the bottom by day, large males alone; rests at night |
| Atlantic blue tang, *Acanthurus coeruleus* | Coasts and shallow seas of lukewarm and warm oceans | 10–39 cm, mostly around 22; young from 4 | Troops near the bottom by day; rests at night. Below 8 cm yellow |
| Yellowtail snapper, *Ocyurus chrysurus* | Coasts and shallow seas of lukewarm and warm oceans | 14–65 cm, rarely to 86.3, mostly around 36 | Loose shoals in open water above the reef, day and night |
| Nassau grouper, *Epinephelus striatus* | Coasts and shallow seas of warm oceans | 20–95 cm, rarely to 122, mostly around 52 | Alone; lies in wait near the bottom by day. Hunts fish up to 35 % of its own length |
| Green moray, *Gymnothorax funebris* | Coasts and shallow seas of lukewarm and warm oceans | 50–200 cm, rarely to 250, mostly around 140 | Alone near the bottom at night; hides by day. Hunts fish up to 25 % of its own length. Bites whoever hurts or corners it |
| Southern stingray, *Hypanus americanus* | Coasts and shallow seas of lukewarm and warm oceans | Disc 25–125 cm wide, rarely to 150, mostly around 80 | Alone; glides over the bottom at night and lies on it by day. Stings whoever steps on it or hits it with a bare hand |
| Common stingray, *Dasyatis pastinaca* | Coasts and shallow seas of temperate and lukewarm oceans | Disc 20–70 cm wide, rarely to 140, mostly around 45 | Alone; glides over the bottom at night and lies on it by day. Stings whoever steps on it or hits it with a bare hand |
| Bluespotted ribbontail ray, *Taeniura lymma* | Coasts and shallow seas of the warm Indo-Pacific and the Red Sea | Disc 12–35 cm wide, mostly around 23 | Alone; glides over the bottom at night and lies on it by day. Stings whoever steps on it or hits it with a bare hand |
| Ocellate river stingray, *Potamotrygon motoro* | Rivers, lakes and swamps of hot climates in South America | Disc 15–50 cm wide, mostly around 35 | Alone; lies on the bottom, day and night. Stings whoever steps on it or hits it with a bare hand |
| Blacktip reef shark, *Carcharhinus melanopterus* | Warm coasts and shallow seas of the Red Sea, the Indian and the Pacific Ocean | 55–160 cm, rarely to 180, mostly around 120 | Alone or in small groups, day and night; shy. Hunts fish up to 30 % of its own length |
| Nurse shark, *Ginglymostoma cirratum* | Coasts and seas of the lukewarm and warm Atlantic | 80–265 cm, rarely to 308, mostly around 220; young from 30 | Alone near the bottom at night; rests on it by day. Bites whoever hurts or corners it. Below 60 cm with small black spots |
| Shortfin mako, *Isurus oxyrinchus* | Open and deep seas, temperate to warm, of all oceans | 100–380 cm, rarely to 445, mostly around 250 | Alone; hunts fish and squid. Never stops swimming; warns with an open mouth |
| Crucian carp, *Carassius carassius* | Ponds, lakes and swamps of cold and temperate climates, seldom rivers | 6–45 cm, rarely to 64, mostly around 17 | Groups of 3–7 near the bottom at night; rests by day |
| European bitterling, *Rhodeus amarus* | Ponds, lakes, slow rivers and swamps of temperate climates | 3–9 cm, rarely to 11.2, mostly around 5.5; from 6 cm on males in violet and red | Groups of 5–12 in open water by day; rests at night |
| European weatherfish, *Misgurnus fossilis* | Ponds, lakes, swamps and slow rivers of temperate climates | 9–28 cm, rarely to 30.7, mostly around 17 | Alone; lies on the bottom, active at night. Comes up for air about every four minutes |
| Common barbel, *Barbus barbus* | Rivers of temperate climates | 15–90 cm, rarely to 120, mostly around 42 | Groups of 3–6 near the bottom at dusk and dawn; rests in between |
| Eurasian minnow, *Phoxinus phoxinus* | Rivers and lakes of cold and temperate climates | 3–11 cm, rarely to 14, mostly around 7; below 6.5 cm males with red bellies | Shoals of 8–18 in open water by day; rests at night |
| Burbot, *Lota lota* | Rivers and lakes of cold and temperate climates | 18–100 cm, rarely to 152, mostly around 42 | Alone near the bottom; hunts fish at night, rests by day |
| White seabream, *Diplodus sargus* | Coasts and shallow seas of lukewarm oceans, down to 25 blocks | 10–39 cm, rarely to 45, mostly around 22 | Shoals of 2–8 near the bottom by day; large ones alone; rests at night |
| Bogue, *Boops boops* | Coasts and seas of lukewarm oceans, down to 40 blocks | 9–33 cm, rarely to 40, mostly around 20 | Shoals of 8–24 in midwater, day and night |
| Brown meagre, *Sciaena umbra* | Coasts and seas of lukewarm oceans, from 4 blocks of water on | 15–55 cm, rarely to 70, mostly around 32 | Groups of 2–6 that hover near the bottom |
| Common dentex, *Dentex dentex* | Coasts and seas of lukewarm oceans, from 5 blocks of water on | 20–84 cm, rarely to 100, mostly around 50 | Alone or in twos by day; hunts fish; rests at night |
| John Dory, *Zeus faber* | Seas and deep seas of temperate and lukewarm oceans, from 8 blocks of water on | 15–66 cm, rarely to 90, mostly around 38 | Alone; hangs near the bottom and stalks fish |
| Greater weever, *Trachinus draco* | Coasts and seas of temperate and lukewarm oceans | 12–42 cm, rarely to 53, mostly around 27 | Alone; lies on the bottom, hunts at night; venomous spines |
| Atlantic menhaden, *Brevoortia tyrannus* | Coasts and shallow seas of temperate and lukewarm oceans | 10–38 cm, rarely to 50, mostly around 26 | Shoals of 10–24 near the surface, day and night. Swims with its mouth open to filter plankton |
| Striped bass, *Morone saxatilis* | Coasts and shallow seas of temperate oceans | 20–120 cm, rarely to 137, mostly around 65 | Groups of 2–4 in open water, day and night, alone from 90 cm. Hunts fish up to 40 % of its own length |
| Bluefish, *Pomatomus saltatrix* | Coasts and seas of temperate and lukewarm oceans, also deep ones, from 4 m of depth | 18–100 cm, rarely to 130, mostly around 55 | Schools of 4–8 in open water, day and night. Hunts fish up to 45 % of its own length. Bites if hurt or cornered |
| Black sea bass, *Centropristis striata* | Coasts and shallow seas of temperate and lukewarm oceans | 13–55 cm, rarely to 66, mostly around 30; pale young with a dark stripe from 6 cm on | One to four near the bottom by day; from 36 cm males with a blue hump; rests at night |
| Tautog, *Tautoga onitis* | Coasts and shallow seas of temperate oceans | 13–70 cm, rarely to 91, mostly around 36; green young from 5 cm on | One to three near the bottom by day; from 45 cm dark males with a white chin; rests at night |
| Atlantic bluefin tuna, *Thunnus thynnus* | Seas of cold to warm oceans, also deep ones, from 10 m of depth | 70–270 cm, rarely to 330, mostly around 180 | Schools of 3–5 in open water, day and night. Hunts fish up to 25 % of its own length; some leap when startled |
| Giant Pacific octopus, *Enteroctopus dofleini* | Coasts, seas and deep seas of cold and temperate oceans | 60–250 cm with its arms, rarely to 300, mostly around 180 | Alone; creeps over the bottom at night |
| Wolf-eel, *Anarrhichthys ocellatus* | Coasts, seas and deep seas of cold and temperate oceans | 70–200 cm, rarely to 240, mostly around 145; orange young from 45 | Alone or in pairs; lies on the bottom, day and night |
| Leopard shark, *Triakis semifasciata* | Coasts and seas of temperate oceans | 45–160 cm, rarely to 198, mostly around 125 | Groups of 2 to 5, near the bottom |
| Kelp greenling, *Hexagrammos decagrammus* | Coasts and seas of cold and temperate oceans | 18–50 cm, rarely to 61, mostly around 35 | Alone, near the bottom, by day |
| Kelp bass or calico bass, *Paralabrax clathratus* | Coasts and seas of temperate oceans | 15–60 cm, rarely to 72, mostly around 35 | Alone or up to three, by day |
| Blacksmith, *Chromis punctipinnis* | Coasts and seas of temperate oceans | 9–25 cm, rarely to 30, mostly around 18; two-coloured young from 3.5 | Shoals of 8 to 24, by day |
| Long-snouted seahorse, *Hippocampus guttulatus* | Coasts and, more rarely, shallow seas of temperate and lukewarm oceans | 8–18 cm, rarely to 21, mostly around 12 | Alone or in twos; stands upright, holds on to seagrass or kelp with its tail and swims slowly to another plant nearby every few minutes. Males have a pouch. Protected: yields nothing |
| Common cuttlefish, *Sepia officinalis* | Coasts and seas of temperate and lukewarm oceans | Mantle 7–30 cm, rarely to 49, mostly around 18; with its arms about two thirds longer | Alone; lies buried in sand, gravel or clay by day, and hovers over the bottom at night, hunting crabs and small fish with two long tentacles. Shoots away backwards behind a cloud of ink. Large males are striped |
| European anchovy, *Engraulis encrasicolus* | Coasts, seas and deep seas of temperate and lukewarm oceans | 6–17 cm, rarely to 20, mostly around 13 | Shoals of 10–24 in midwater, day and night |
| Atlantic bonito, *Sarda sarda* | Coasts, seas and deep seas of temperate and lukewarm oceans | 25–75 cm, rarely to 91, mostly around 50 | Schools of 3–6 near the surface, day and night; hunts fish |
| Turbot, *Scophthalmus maximus* | Coasts and seas of temperate and lukewarm oceans | 18–80 cm, rarely to 100, mostly around 50 | Alone; lies on the bottom and ambushes fish |
| Round goby, *Neogobius melanostomus* | Coasts and seas of temperate and lukewarm oceans, rivers and lakes of temperate climates | 6–23 cm, rarely to 35, mostly around 14; from 17 cm on black males | One to three; rests on the bottom, day and night |
| Spiny dogfish, *Squalus acanthias* | Coasts, seas and deep seas of cold and temperate oceans | 30–115 cm, rarely to 124, mostly around 90 | Packs of 2–5 near the bottom, day and night; hunts fish; venomous spines |
| Beluga sturgeon, *Huso huso* | Coasts and seas of temperate and lukewarm oceans, large rivers of temperate climates | 90–380 cm, rarely to 600, mostly around 215 | Alone in midwater, day and night; hunts fish |

To add one, follow the project skill [`add-species`](.claude/skills/add-species/SKILL.md), from research to the
pictures in the game. In Claude Code: `/add-species pike`.

Every fish has a length of its own, and its drawn size, hitbox, health and speed follow from it. Half of
them are shorter than the typical length and half longer; about one in 400 reaches either end of the range. One in 200
is a giant beyond that range, up to the longest on record (`withGiants`); most giants are only a little larger, and its
shoalmates are ordinary fish.
Shoalmates are of similar size.

What can be hit is a box as long and as narrow as the fish that turns with it. It moves with the square box of
its entity type, because a long one would grow into the bank on a turn and let the fish swim into the wall.

Health is `20 × √(mass / 75 kg)` in half hearts, at least 1, with the mass from the published
length-weight relationship. A player is the measure: 75 kg and 20.

### Venom

`venom` in `FishBiology` says for how many seconds a prick by a species' spines poisons a player. Such a fish never attacks: it
pricks who swims into it or hits it with a bare hand. A weapon or a water bucket is safe. Like all poison it does not kill.
A ray lets itself be touched and stings only who steps on its back or hits it with a bare hand.

### Leaping

`withLeap` in `FishBiology` makes a species leap out of the water when startled (`biology/Leap`, `entity/Leaping`): by a player, by a blow, or by
the oars of a boat within five blocks, which other fish do not mind. It says what part of them leaps and how high at most. The rest follows from the
length and the greatest speed, for a fish leaves the water no faster than it swims. It leaps only where the arc is free and ends in water, never
in a tank, and neither hurts nor pushes anyone.

`withClimb` lets a species leap up waterfalls (`biology/Climb`, `entity/ai/ClimbGoal`, `entity/ai/Waterfall`): so many times its length and
so many metres high at most, as measured. Now and then it looks for falling water within eight blocks that ends in water and comes over an edge
it can reach, swims there and tries up to six times. A step of one block is easy for all four species, one of two blocks for most sockeye salmon
and larger trout, one of three only for large rainbow trout, and brook trout stay below two. There has to be a block of air above
the upper water. Kept fish do it too if both waters are one tank.

### The deep

`swimLevel` says where between surface and bottom a species swims. `DEEP` ones stay as far below the surface as `highest` in their
`Habitat` says, `DEEP_BY_DAY` ones too, but at night they rise into the upper nine blocks (`entity/ai/CruiseGoal`). Minecraft's deep
oceans have some 30 blocks of water where nature has thousands of metres, so the lower half of that is their deep sea.

Where `withSmallMales()` meets a `maleLength` below the size at which others are grown up, the males are dwarfs, as in the anglerfish:
every other animal is one, and nothing is of a length in between.

### Jellyfish

A `DRIFTING` animal goes where the water goes (`entity/ai/Currents`), only holds its depth and never sleeps. A `FLOATING` one lies
on the surface. Neither flees, takes a bait or gives meat. Hunters leave them alone.

`entity/WildJellyfish` is their base. They are a guild of their own, `DRIFTER`, and take their places from the small fish. The
dangerous ones are kept few with `withAtMost`.

`withTentacles` in `FishBiology` says how far arms and tentacles hang below the bell, as a share of its width, and how badly they sting.
They sting along that whole length, though only the bell can be hit. Armour helps, a weapon does not, and the harm goes by `Sting`:

| Sting | Touch | Afterwards |
| --- | --- | --- |
| `HARMLESS` | nothing | |
| `MILD` | half a heart | |
| `PAINFUL` | half a heart | poison for 6 seconds |
| `SEVERE` | 1½ hearts | poison for 15 seconds, nausea for 10, weakness for a minute |
| `DEADLY` | 3 hearts | wither II for 10 seconds, slowness for 15: a healthy player barely survives one touch, but not two |

### Lying, crawling and shelter

`swimStyle` says how a species spends its active hours. What lies or creeps on the bottom sinks onto it (`entity/ai/Landing`),
as all do for their rest. `CRAWLING` moves over the ground from place to place, seldom up or down by more than two blocks, and
swims only to flee. Species that are active at night compare twelve places before they rest and take the one with the most walls and roof
around it.

`BURROWING` animals live in a hole in sand, gravel, clay or dirt (`entity/ai/BurrowGoal`). The hole is no block; the model has the
movements `burrow` and `hide`, in which y = 0 is the ground. The front part stands out and faces the current, which turns once
around in 40 minutes. They withdraw when hurt, at their time of rest, and from players: at 3.5 blocks if they live in a colony, else at
1.8, and less than half of that if the player sneaks. Hidden ones cannot be hit, hunted or noted in the field guide. Without such
ground they swim about. They do not come to a bait. The `Posture` of an animal tells the clients about all this.

`body` in `FishBiology` says what kind of animal it is. An `OCTOPUS` counts its length to the tip of a stretched arm but takes up only
three fifths of that, leaves ink when frightened, at most every 30 seconds, does not leap on land, does not come up to a bait and is
cut into arms instead of fillets. A `PUFFER` swells into a ball when frightened (movement `puffed`), hardly moves meanwhile, and
is itself again five seconds after the danger is over. That keeps no hunter off yet. The length of a `TURTLE` is that of its
shell. It breathes air, takes no harm on land and crawls back to water within 12 blocks (`ReturnGoal`). It is `isSpared`: no loot, no fillet,
no angler catches one, because turtles are protected. Of other animals it eats only crabs. Its place to breed is `LAND`, which no tank offers.
The length of a `RAY` is the width of its disc; the tail comes on top of that. Hunters judge it by its weight, as they do crabs.

### Walking

Every animal extends `entity/WildAnimal`: what it is, how it fares, what a player can do with it. Those that swim add `WildFish`, those that
walk `WildWalker`. The length of a `CRAB` is the width of its shell. `WALKING` animals go straight to a place with the nearer side ahead and
climb what is in between (`entity/ai/WalkControl`), without looking for a path. At night or in the rain wild ones walk up to four blocks
ashore for one to three minutes (`StrollGoal`), never out of a tank. They run from players, back into the water if they are on land, and
raise their claws at one who stays close (`ScuttleGoal`). They need no air and do not come to a bait. A hunter takes a crab only if its
`FieldNotes` name crustaceans, and by weight: 5 cm of shell count as a fish of 16 cm.

### Breathing air

`breathInterval` in `FishBiology` says how many seconds a species that needs air stays under between two breaths, three times as
long at its time of rest. It then
rises until its mouth is out of the water, gulps and goes down again (`entity/ai/AirGoal`). Under ice or a roof it tries
again every ten seconds, but it does not drown: a player's building should not kill animals unseen.

A whale (`BodyPlan.WHALE`, set by `withBlow`) breathes through the hole on its head instead: it rises while it swims on, blows three to five times and
dives (`BlowGoal`). `biology/Blow` says where the hole is, how high the blow rises and whether it leans forwards and to the left.

### Giants

A species that is usually 5 m long or more (`FishBiology.isHuge`) needs rules of its own, because the game only looks at the small box in an
animal's middle:

- **Being hit:** `platform/BodyPart` lines three to eight parts up along the body. What hits one hits the animal. Its own box cannot be hit.
- **Finding a way:** no paths from block to block. `entity/ai/OpenWater` looks at the water along the whole body, on the way there and beyond, and
  `RoamGoal` strings such ways together. It swims in curves that are wider the longer it is, and never steeply.
- **Settling:** it appears 64 to 96 blocks away, only where it fits into the water from snout to tail, and goes beyond 128, or at the simulation distance if that is less. That is
  wider than a region, so it comes in any of the regions around the player that suits it, and all that have not gone yet are counted.
- **Players:** it does not flee from divers and boats, only when hurt. It leaves nothing, and no angler catches it (`isSpared`).

`withSieve` is for those that filter their food: now and then they swim with an open mouth (`SieveGoal`).

Large sharks (`ROVING`) breathe by swimming, so they never stop, not even at night or in a tank. `entity/ai/RoveGoal` strings long ways through
clear water together, each begun before the last one ends, and `FishMoveControl` lets them swim curves that are wider the longer they are. A
player who is only near does not frighten them. Now and then one passes a diver at arm's length to have a look, up to three times, and
then loses interest for some minutes. The `swim` of the great hammerhead lies on its side, and the field guide shows its upright `idle`.

### Defence

No animal goes after players. `defence` in `FishBiology` says what one does to somebody who hurts it from within four body lengths or 6 blocks, or
keeps close to it for two seconds while it flees: with `BITES` it bites once and makes off, with `WARNS` it warns whoever
corners it first, and bites at once only when it is hurt (`entity/ai/DefendGoal`). It also warns a player who rushes at it faster than one swims without sprinting, within 4 blocks, or 7 if
it has no way out. Its movement is then `threat`; after two seconds it bites whoever is still within 2 blocks. Whoever backs off is left alone. After a bite it
only flees for half a minute. How strong a bite is follows from its mass (`FishBiology.bite`), and the game adds the difficulty. Give a species a
defence only if a source tells of it.

### Hunting

A species with `Hunting` in its `FishBiology` eats other fish of this mod that fit its mouth, its own kind included.
Only a hungry one looks for prey, within 10 blocks or, if it lies on the bottom, 2.5, and it tries another place more
often than a sated one. It swims up, creeps the last stretch, strikes from about its own length away, a lionfish or gar
from a third of it, holds the catch crosswise, turns it round and swallows it head first. In 2 to 5 of 10 strikes,
as `Hunting` says for each species, the prey notices in time and darts aside; then the hunter waits for half a minute.
Everything it could eat nearby flees. One of a shoal lets its prey go when that would take it more than 11 blocks
away from its leader.

How long a meal lasts follows from both weights and the daily ration: a roach of 18 cm keeps a pike of
60 cm for two and a half days. Hunger is saved with the animal and only runs while it is loaded. A new hunter
starts as one that has eaten within the last day.

Named fish and those with `PersistenceRequired` are never prey. Players and vanilla fish are not either, and
eaten fish leave no drops.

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

A pair then swims circles around each other above the place, and half a day later two or more young appear there. Using the
field guide on a kept fish tells which needs are met (`guide/TankReport`); sneaking opens the book instead.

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

The facts come from `FishBiology` and `Habitat`, so the guide cannot contradict the animals; a species adds only the
short text `guide.waterwildlife.<name>`. The map colours the realms of its `Habitat`, not its exact range; the pointer on
it shows their names. `tools/world_map.py` draws it, with a picture for each `Realm`. Numbers that are our estimates, such as speeds and shoal sizes, are left out.

`guide/Watching` looks through the eyes of each player twice a second. The server owns the journals and sends one
when its player opens the book. Seven advancements have a tab of their own; `tools/items.py` writes them, and the
code awards their criteria by name.

## Spawning

This mod's animals do not use vanilla's spawning, which draws a species by biome alone and gives all
small fish one common limit. `world/WildlifeSpawner` settles the waters instead, by rules in `ecology/`
that know nothing of Minecraft and are tested without it:

1. **Survey.** Every region of 64×64 blocks is sampled for water: its kind (river, still water, swamp,
   coast, sea, deep sea, cave), area and depth. The climate comes from the land around, because a river biome
   has the same temperature in a desert as in a taiga. The sea has a temperature of its own, by the biome
   tags `waterwildlife:sea/frozen`, `cold`, `lukewarm` and `warm`; an ocean in none of them counts as
   temperate, or as its own temperature says.
   Caves are dark pools of still source water at least 10 blocks below the top of the ground, one below the other if
   there are several, but not below an ocean. They have the climate of the land above.
2. **Region.** The seed decides which part of the real world a water takes its species from; see below.
3. **Community.** The world's seed decides for cells of 256×256 blocks which of the suitable species live
   there and how plentiful each is. A lake keeps its species, and the next one may have others.
4. **Stock.** The amount of water sets how many animals a region holds. Small fish, large fish, predators
   and bottom dwellers have a share each, so no group crowds out another. Drifters, giants and large sharks come on top. With `withAtMost` a species stays scarce even where it is the only one of its guild. A pond too small for a whole
   shoal has either one or none. Caves have a stock of their own, which takes nothing from the lake above, and the room
   of guilds that a cave lacks goes to those it has, because most have a single species.
   Each animal there has three times the water, for caves have little food.
5. **Limits.** `maxPerPlayer` cuts this down around each player, for each group by itself and for all its species alike. The last
   animal of a species always stays, unless a very low limit has fewer places than the group has species. The limits count on
   the player's side of the ground only: on caves below, on all other waters above.
   `ecology/SettledArea` fits them to the size of the area, which a low simulation distance makes smaller.
6. **Population.** Each species has a level in each region, from 0 for none to 1 for the usual number. It thins out
   what the limits leave; see below.
7. **Settling.** Twice a second the species furthest below its number gets one group, 24 to 80 blocks away
   and out of sight. Only on arrival does it happen nearer, so that no water is empty at first sight.
   Losses are made good only when a whole group is missing, or a third of a small stock; else eaten fish
   would come back one by one and shoals would fall apart. Animals more than 96 blocks from every player are
   taken away. All this is for the usual `areaSize`. Giants come and go farther off, see "Giants".

Only animals that came by themselves count and are taken away, which is saved with each (`Settled`). Those that someone
put there stay for good, whether with a spawn egg, a command, a spawner block or another mod, and so do named ones, those
from a bucket and those with `PersistenceRequired`. The game rule `doMobSpawning` and the server option `spawn-animals` apply.

Only the Overworld is settled, and the dimensions in `spawning.additionalDimensions` (`world/Dimensions`). There the same
rules apply, so the climate has to suit a species, and water under a ceiling counts as a cave. Animals that are left in
a dimension taken off the list go once no player is near.

### Regions

Every species names in its `Habitat` the realms it is native to (`ecology/Realm`): a continent or a part of one for fresh
water, a part of an ocean for the sea, because the two coasts of one continent share few fish. There are ten of each,
divided where most fish differ and the climate alone does not keep them apart. Only native ranges count, not where people
have introduced it.

Some seas exist only in their climate: the Arctic is never warm, and the Red Sea never cold. So a species may only name
them if it lives in that climate, which `RealmsTest` checks. `Realm.key()` is what worlds save and what the seed is mixed
with; it never changes, so when a realm is divided, its largest part keeps the key and its areas in existing worlds.

`ecology/Realms` divides the world into areas of about `nativeRegionSize` blocks with irregular borders. In each, the
seed puts the realms in an order, once for rivers and lakes together, once for swamps, once for the sea and once for caves. So a river
keeps its fish whatever land it crosses, while two swamps may differ. The first realm that has a species for the water is
its own. Others help out only as long as it lacks a shoal of small fish or a predator, its neighbours (`Realm.isNear`)
first, so no water is empty and no species is without a home while a realm has few species. The more species a realm gets, the less it borrows.
Caves never borrow: their fish live nowhere else, and a cave needs no predator.

Operators can look at a region and change it, wherever they stand or for a rectangle:

```
/waterwildlife region
/waterwildlife region set east_asia
/waterwildlife region set europe swamp
/waterwildlife region set indo_pacific -2000 -2000 2000 2000
/waterwildlife region reset
```

Without corners, the command changes the whole area around. `inland`, `swamp`, `sea` or `cave` limits it to these waters; without
one, it covers all that suit the region. Fish that no longer belong there go at once, but not those that a player put there.
The choice is by cells of 256×256 blocks, goes before the seed, and is saved in `data/waterwildlife_regions.dat` of each
dimension (`world/ChosenRealms`).

### Populations

A visible fish stands for `fishPerVisibleFish` animals, so taking one lowers its species' level by a small step. Players
do that by rod, by bucket and by killing, and only animals that came by themselves count. `ecology/PopulationRules` says
what time does then, in days of the game:

- **Growth** follows from body mass, light species being faster, so a new species needs no number for it. Newcomers from
  elsewhere add a little each day. From the lowest level, small fish are back at 90 % within 2 to 3 days and pike
  within 4 to 5; a tiny neon tetra needs one day, a huge arapaima ten.
- **Predators and prey.** The usual number already includes the usual hunting, so an eaten fish is replaced and changes no
  level. If prey is scarce, its predators decline to at least 55 % within about a week; if predators are scarce, their
  prey rises by at most 30 %. Who hunts whom follows from `Hunting` and the typical lengths.
- **Bites** come as often as the square root of the level says: half as often at a quarter.

`world/Populations` saves the regions that are not at their usual number, in `data/waterwildlife_populations.dat` of
each dimension. What happened while nobody was near is worked out when someone comes back. Sleeping counts as the time
it skips. The growth rates and the strength of the bond between predator and prey are estimates.

Swamps are the biome tag `waterwildlife:is_swamp`; the other waters use vanilla's own tags, so most biomes of
other mods work by themselves; [docs/supported-mods.md](docs/supported-mods.md) lists the ones looked at. For the
rest there are tags that data packs can extend:

| Biome tag | Effect |
| --- | --- |
| `waterwildlife:climate/cold`, `temperate`, `warm`, `hot` | The land counts as 0.25, 0.7, 1.2 or 2.0, whatever its own temperature. For biomes whose temperature does not fit what they stand for, such as the mangrove swamp with that of plains. `warm` is for jungles, `hot` for savannas and deserts. |
| `waterwildlife:sea/frozen`, `cold`, `lukewarm`, `warm` | The sea counts as 0, 0.25, 0.75 or 1. `cold` and `warm` include the loaders' tags for cold and hot biomes, so most seas of other mods need no entry. |
| `waterwildlife:above_deep_sea` | Islands in the sky whose biome reaches down to the sea below: up to sea level, the water counts as deep sea. |
| `waterwildlife:lifeless` | No animal of this mod settles in its water, such as hot springs and dead seas. |

The animals are registered in the category `MISC`, the only one vanilla does not count, so they take no
room from cod, salmon or squid. Other mods that read vanilla's spawn lists do not see them.

## Tests

Unit tests in `common/src/test` cover the rules that need no game. `dev/WildlifeGameTests` covers the rest in a
running server: drops, recipes, saving, buckets, both ways of fishing, the field guide, that a lake fills with its community,
that it recovers from overfishing, that shoals are calm in a tank, and that a pair raises young there.

```powershell
python tools/check.py
```

builds both versions and runs the unit tests and those game tests whose result the change can alter: none for texts and
models, about a third for a new species, all for shared code. What has passed is remembered for every worktree. `--plan` only says
what would run, `--quick` compiles and tests NeoForge without the game, `--all` runs everything.

Single game tests or groups (`species`, `behaviour`, `cost`) run with:

```powershell
./gradlew :neoforge-1.21.1:runGameTestServer -PgameTests=species,barracudasHuntAndStayAShoal
```

Read the result in the module's `run/gametest/logs/latest.log`; Gradle may report success without it.

One of these tests measures the **server cost** with four players and 200 to 230 of our animals, beside 240 vanilla
cod. It fails if one of ours costs more than 1.5 cod, because a limit in milliseconds would judge the computer. In
December 2026 ours took 1.9 to 4.7 ms per tick and the cod 2.5 to 5.4 ms, depending on how busy the computer was and
alike on both versions. The spawner's part stayed below 0.1 ms.

## Playing with other mods' biomes

For checking whether the animals find their waters there. No test needs it, and no other client loads these mods.

```powershell
./gradlew :neoforge-1.21.1:runClientBiomes
```

```powershell
./gradlew :forge-1.20.1:runClientBiomes
```

That is Biomes O' Plenty. `-PbiomeMods=terralith` picks another mod, or several with commas; each module's `gradle.properties`
names and pins them as `biome_mods`. The worlds are kept in `<module>/run/biomes`. Given for `runClientBridge`,
`-PbiomeMods` adds the mods there too. The scripts of the add-species skill do that with `clients.py start --biome-mods`, and
`habitat.py --biomes biomesoplenty:lush_savanna` then visits a biome.

`python tools/biomes/survey.py` lists how this mod sees every biome of the mods that `./gradlew syncBiomeMods -PbiomeMods=...` has
fetched, without starting the game.

## Playing with shaders

For looking at the animals by hand. No test needs it, and the normal client stays without shaders.

```powershell
./gradlew installShaderPacks
```

```powershell
./gradlew :neoforge-1.21.1:runClientShaders
```

```powershell
./gradlew :forge-1.20.1:runClientShaders
```

The first downloads 21 packs, which `tools/shaderpacks/targets.json` pins, and is needed once. The client uses the game folder of
`runClient`, so the worlds are the same. Pick a pack under *Options, Video Settings, Shader Packs*; other packs can be put into
`<module>/run/shaderpacks` by hand.

| Module | Shaders | Renderer |
| --- | --- | --- |
| `neoforge-1.21.1` | Iris | Sodium |
| `forge-1.20.1` | Oculus | Embeddium |

Euphoria Patches comes along and adds its own versions of the two Complementary packs. The versions are pinned as `shader_mods`
in each module's `gradle.properties`. Not every pack need work with Oculus, which corresponds to an older Iris.
`-PwithShaders` gives `runClientBridge` the same mods, for pictures with shaders.

## Driving a client from a script

Both modules integrate the sibling Test Bridge projects:

```powershell
./gradlew :neoforge-1.21.1:runClientBridge
```

```powershell
./gradlew :forge-1.20.1:runClientBridge
```

NeoForge listens on port 9896 and Forge on 9897, so both can run at once and neither collides with the
bridge's default 9876, which other projects use. `-PbridgePort=9894` picks another port. This mod reports under `sources.waterwildlife` in
`/state`, with the length, speed, goal and target of the nearest fish and what the spawner
knows about the waters around, what the player carries and what happens at the
bobber, and offers actions: `waterwildlife.creative_search?text=` types into the creative search and lists what it
finds, `waterwildlife.language?code=` switches the language, `waterwildlife.use_item` right-clicks with the main hand, on
an animal if one is aimed at, `waterwildlife.tooltip` shows the
held item with its tooltip, `waterwildlife.guide?species=&length=` opens the
field guide at a species as if one of that length had been caught, or none seen for 0, `waterwildlife.pause_menu` opens the menu that leads to
the mod list, and `waterwildlife.click_screen?x=&y=` clicks on any screen in GUI
coordinates, `waterwildlife.close_screen` closes it, `waterwildlife.camera?type=third_person_front` looks at the player from outside, `waterwildlife.hold_keys?keys=forward,sprint` keeps keys down until the next call, `waterwildlife.aquarium?block=&from=&to=&filled=&ground=&decoration=` builds an aquarium between two corners `x,y,z`, and `waterwildlife.hover_screen?x=&y=` shows it as if the pointer were there. The endpoints are described in the Test Bridge README.

## Releasing

The workflow **Release** in the Actions tab builds `mod_version` and publishes both jars in one GitHub release, tagged
`v<version>`. If you tick them, it then uploads the same jars to CurseForge and Modrinth, with GeckoLib as a required dependency.

1. `mod_version` in `gradle.properties` names the release. Raise it only if that version is already published. Its notes are in
   `changelogs/<version>.md`, below a heading that ends in the version, and go to all three sites as they are.
2. Run `python tools/check.py` and push to `master`. The workflow runs the unit tests only, not the game tests.
3. Run the workflow with `dry_run` ticked, as it is by default. It shows the notes and uploads, and keeps the jars to try out.
4. Run it again without `dry_run`. This works on `master` only.

Each site is set up once. Tokens are repository secrets (Settings > Secrets and variables > Actions):

| Site | In `gradle.properties` | Secret |
| --- | --- | --- |
| GitHub | | none needed |
| CurseForge | `curseforge_project_id` | `CURSEFORGE_API_TOKEN`, from <https://legacy.curseforge.com/account/api-tokens> |
| Modrinth | `modrinth_project_id`, empty until there is a project | `MODRINTH_API_TOKEN`, from <https://modrinth.com/settings/pats> with the scope "Create versions" |

If an upload fails, or a site is to follow later, run the workflow again for the same version: it takes the jars from the GitHub
release and sends only what is missing. If it is not known whether a file arrived, it stops there. Look for the
file on the site, also among those awaiting approval, and tick `retry_unconfirmed` only if it is not there.

## License

Water Wildlife, code and assets alike, is licensed under
[Creative Commons Attribution-NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/)
(CC BY-NC 4.0). The full text is in [`LICENSE`](LICENSE). You may share and change it if you credit Wolff,
link the license, say what you changed, and do not use it commercially.

In addition, you may use the unmodified mod in modpacks, on servers, and in videos, streams and screenshots,
even if these earn money. Selling the mod or its assets, or using them in another paid product, is not allowed.
