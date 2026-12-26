# Configuration

`config/waterwildlife-common.toml`, read again whenever it is saved:

| Option | Default | Effect |
| --- | --- | --- |
| `spawning.disableAllOtherAquaticSpawns` | `false` | Stops every aquatic mob but ours from spawning naturally in the Overworld, those of other mods included: all that spawns in water, so drowned and guardians too, and turtles. The rod then catches other fish only where no fish of this mod lives. Existing mobs, spawn eggs, buckets, spawners and commands are unaffected. |
| `spawning.disableVanilla.<mob>` | `false` | The same for one vanilla mob, in every dimension: `cod`, `salmon`, `tropical_fish`, `pufferfish`, `squid`, `glow_squid`, `dolphin`, `axolotl`, `turtle`, `drowned` or `guardian`. |
| `spawning.areaSize` | `192` | How wide the area around each player is in which animals settle, in blocks, from 128 to 320. The limits below grow and shrink with it, so twice the width means four times the animals and server time. Small fish and bottom dwellers are the exception: nobody sees them from afar, so they settle within 64 blocks and a larger area has no more of them. It never reaches beyond the simulation distance of the server, and follows that when it changes: 5 chunks make it 160 wide. |
| `spawning.maxPerPlayer.<group>` | see effect | Most animals of one group that settle around one player by themselves in an area of the usual size: `small_fish_nearby` 220 (also medium ones, up to about 40 cm, within 64 blocks), `large_fish` 20, `predator` 13, `bottom_dweller_nearby` 45 (within 64 blocks), `drifter` 8 (jellyfish), `giant` 7, `shark` 6. The species of a group share its number, so a lower one makes waters emptier but not poorer in species. `0` turns a group off. |
| `spawning.additionalDimensions` | `[]` | Dimensions besides the Overworld where animals settle and bite, such as `["twilightforest:twilight_forest"]`. Elsewhere the rod catches what vanilla gives. Buckets and spawn eggs work in every dimension. |
| `spawning.nativeRegions` | `true` | Every water takes its animals from one part of the real world, so that European and American fish do not share a lake. If `false`, all species that suit a water may live there together. |
| `spawning.nativeRegionSize` | `1200` | How large the areas of one region are on average, in blocks, before neighbouring ones join. |
| `spawning.regionsFollowLandscape` | `true` | Regions end where cold, temperate and warm country meet if that is near, and neighbouring areas of one climate can join, so that uniform country has large regions and varied country small ones. If `false`, their borders lie anywhere. |
| `spawning.salmonOutsideRuns` | `0.25` | How many salmon and beluga sturgeon rivers hold outside the three days of each moon in which they climb them, as a part of their usual number. `1` makes them the same all the time. |
| `spawning.shoalSize` | `1.0` | How large shoals can grow, from `0.25` to `3`. Most are small and a few large, up to about 60 fish for herring and sardines. Only their sizes change, not how many fish there are. |
| `spawning.changingAbundance` | `true` | The number of small fish changes from place to place and over the days, between 50 % and 100 % of `small_fish_nearby`. If `false`, it is 75 % everywhere and always. |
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
| `fieldGuide.revealAllSpecies` | `false` | Shows every species in the field guide from the start. If `false`, each is a dark outline until the player has watched one. Discoveries, catches and advancements are recorded either way. `/waterwildlife guide reveal on` or `off` decides for single players. |
| `events.eelNights` | `1.0` | On rainy nights around new moon eels run down the rivers. At `1` on five nights of each moon, at `2` on all, `0` is never. |
| `events.spawningGatherings` | `1.0` | How many places there are where fish of one species meet around full moon. `2` is twice as many, `0` none. The same scale for all events below. |
| `events.jellyfishBlooms` | `1.0` | For some days one stretch of sea is full of jellyfish of one species. |
| `events.baitBalls` | `1.0` | Small fish pack into a ball by day, and hunters come to feed. |
| `events.whaleFalls` | `1.0` | A dead whale lies on the bottom of the deep sea and feeds others. |
| `events.rareVisitors` | `1.0` | A single animal strays from the seas next to its own. |
| `events.afterRain` | `1.0` | How much more active fresh waters are while it rains and for five minutes after it: hunters get hungry again sooner, and fish bite more readily. `0` is not at all. |
| `defence.animalsBite` | `true` | Some animals bite once when they are hurt, cornered or pressed on in spite of a warning. If `false`, they only warn and flee, and electric fish give no shocks to players. On Peaceful they never bite or shock. |
| `defence.biteStrength` | `1.0` | How strong bites and electric shocks are. At `1` a shark of 130 kg takes four hearts of a player without armour, most others far less. |
| `defence.urchinSpines` | `1.0` | What it costs to step on a sea urchin or hit it with a bare hand, in half hearts. Anything worn on the feet protects them. `0` makes urchins harmless. |
| `holdingOn.enabled` | `true` | Sharksuckers ride on large animals and lampreys suck the blood of fish. If `false`, they only swim. |
| `holdingOn.lampreyHarm` | `1.0` | What a meal of a lamprey costs the fish, in half hearts. It never takes a fish below half its health, and leaves kept ones alone. |
| `holdingOn.mostPerAnimal` | `2` | So many may hold on to one animal at once, 1 to 3. |
| `escorting.enabled` | `true` | Pilot fish swim along with large sharks, rays and turtles. If `false`, they only swim about in their shoals. |
| `feeding.animalsEatStarfish` | `true` | Harlequin shrimps and Triton's trumpets feed on wild starfish of their reefs now and then. A large starfish dies only after several meals. |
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
