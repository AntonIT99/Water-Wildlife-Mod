# Spawning

This mod's animals do not use vanilla's spawning, which draws a species by biome alone and gives all
small fish one common limit. `world/WildlifeSpawner` settles the waters instead, by rules in `ecology/`
that know nothing of Minecraft and are tested without it:

1. **Survey.** Every region of 64×64 blocks is sampled for water: its kind (river, still water, swamp,
   coast, sea, deep sea, cave, river mouth), area, depth and ground. The climate comes from the land around, because a river biome
   has the same temperature in a desert as in a taiga. The sea has a temperature of its own, by the biome
   tags `waterwildlife:sea/frozen`, `cold`, `lukewarm` and `warm`; an ocean in none of them counts as
   temperate, or as its own temperature says. A beach without an ocean near it goes by the land, but is never warmer than a warm sea.
   Caves are dark pools of still source water at least 10 blocks below the top of the ground, one below the other if
   there are several, but not below an ocean. They have the climate of the land above.
2. **Region.** The seed decides which part of the real world a water takes its species from; see below.
3. **Community.** The world's seed decides for cells of 256×256 blocks which of the suitable species live
   there and how plentiful each is. It takes no more species of a group than have room there in small shoals (`Guild.roomForShoals`),
   common ones more often, and a shoaling one first. So a new species never thins out the shoals of the others.
   Of the shoaling species of one water, there can be up to six times as many of one as of another, so that one of them is often numerous enough for a large shoal.
   A lake is one water, however many cells it covers: `ecology/WaterBody` follows it across regions, and `world/Lakes` saves
   which cell it goes by, so that it keeps its species whichever shore is seen first. The next lake may have others.
4. **Stock.** The amount of water sets how many animals a region holds. Small fish, large fish, predators
   and bottom dwellers have a share each, so no group crowds out another. Drifters, giants and large sharks come on top. With `withAtMost` a species stays scarce even where it is the only one of its guild. A pond too small for a whole
   shoal has either one or none. Caves have a stock of their own, which takes nothing from the lake above, and the room
   of guilds that a cave lacks goes to those it has, because most have a single species.
   Each animal there has three times the water, for caves have little food.
   Ground and runs shift the shares; see [Ground, river mouths and runs](#ground-river-mouths-and-runs).
5. **Limits.** `maxPerPlayer` cuts this down around each player, for each group by itself and for all its species alike. The last
   animal of a species always stays, unless a very low limit has fewer places than the group has species. Where waters with
   different species meet and not all shoals have room, those of the nearest water stay whole and the others wait. The limits count on
   the player's side of the ground only: on caves below, on all other waters above.
   For small fish the limit is the most there can be. `ecology/Plenty` says how much of it there is, from 50 % to 100 %, 75 % on average: it changes over some 256 blocks
   and two days, so that the same bay is full of fish on one day and quiet on another. `spawning.changingAbundance = false` makes it 75 % always.
   `ecology/SettledArea` fits them to the size of the area, which a low simulation distance makes smaller.
   Small fish and bottom dwellers settle only within 64 blocks (`Guild.isNearby`): the game does not even send them to a client
   from beyond that, so farther out they would use up the limit where nobody sees them.
6. **Population.** Each species has a level in each region, from 0 for none to 1 for the usual number. It thins out
   what the limits leave; see below.
7. **Settling.** Twice a second the species furthest below its number gets one group, 24 to 80 blocks away, or up to 56
   for small fish and bottom dwellers, and out of sight. Only on arrival does it happen nearer, so that no water is empty at first sight.
   How large the group is, `ecology/Shoals` draws each time; see [Shoals](#shoals).
   Losses are made good only when a whole group is missing, or a third of a small stock; else eaten fish
   would come back one by one and shoals would fall apart. Animals more than 96 blocks from every player, or 64 for
   small fish and bottom dwellers, are taken away. All this is for the usual `areaSize`. Giants come and go farther off, see [Giants](behaviour.md#giants).

### Shoals

Counts of real schools find no usual size. The larger, the rarer, as a power law up to a limit, for schools meet and part all the time
([Bonabeau, Dagorn and Fréon 1999](https://pmc.ncbi.nlm.nih.gov/articles/PMC16356) for tuna,
[Niwa 2003](https://arxiv.org/abs/cond-mat/0305241)). `Shoals.size` draws a size n as often as 1/n says, from half of `minGroup` up to `maxGroup`. So of herring, three shoals in ten have
fewer than ten fish, and one in six has 40 or more. What is smaller than four, such as pairs, does not shrink.

The largest shoal is 60 for fish known for enormous schools, such as herring, sardines, anchovies, mackerel and krill, 40 for others that live in large ones, such as
roach, bleak and neon tetras, and 30 for some more. These are estimates: real schools of herring have millions, and a server bears few of them.
`spawning.shoalSize` changes all of them. A large shoal may have more fish than its species has places in one region of 64 blocks, but not more than 1.3 times
what all small fish have there, so a pond never gets one. When the leader is eaten, its followers go on behind one of them.

Only animals that came by themselves count and are taken away, which is saved with each (`Settled`). Those that someone
put there stay for good, whether with a spawn egg, a command, a spawner block or another mod, and so do named ones, those
from a bucket and those with `PersistenceRequired`. The game rule `doMobSpawning` and the server option `spawn-animals` apply.

Only the Overworld is settled, and the dimensions in `spawning.additionalDimensions` (`world/Dimensions`). There the same
rules apply, so the climate has to suit a species, and water under a ceiling counts as a cave. Animals that are left in
a dimension taken off the list go once no player is near.

## Regions

Every species names in its `Habitat` the realms it is native to (`ecology/Realm`): a continent or a part of one for fresh
water, a part of an ocean for the sea, because the two coasts of one continent share few fish. There are twelve of each,
divided where most fish differ and the climate alone does not keep them apart; [Regions of the world](regions.md) says what that takes and
where the smaller parts of the world belong. Only native ranges count, not where people
have introduced it.

Some seas exist only in their climate: the Arctic is never warm, and the Red Sea never cold. So a species may only name
them if it lives in that climate, which `RealmsTest` checks. `Realm.key()` is what worlds save and what the seed is mixed
with; it never changes, so when a realm is divided, its largest part keeps the key and its areas in existing worlds.

`ecology/Realms` divides the world into areas of about `nativeRegionSize` blocks with irregular borders, which
[follow the landscape](#borders-in-the-landscape). In each, the
seed puts the realms in an order, once for rivers and lakes together, once for swamps, once for the sea and once for caves. So a river
keeps its fish whatever land it crosses, while two swamps may differ. The first realm that has a species for the water is
its own. Others help out only as long as it lacks a shoal of small fish or a predator, its neighbours (`Realm.isNear`)
first, so no water is empty and no species is without a home while a realm has few species. The more species a realm gets, the less it borrows.
Caves never borrow: their fish live nowhere else, and a cave needs no predator.

The sea of an area is one on whose shores its land lies in that climate (`Realm.shores`), as far as there is one. So a river of
Europe flows into the eastern Atlantic, the Mediterranean or the Arctic, never onto a reef of the Pacific, and
a river of South America into the cool sea of its south or a warm one of its north. This goes by the land that the
seed wants: an operator who changes the rivers does not change the sea.

### Borders in the landscape

A region should end where the country changes, and not in the middle of a forest. So `world/Zones` asks the world generator whether
each cell of 256×256 blocks is cold, temperate or warm (`ecology/Landscape`), without loading a chunk:

- **Borders.** A cell belongs to the area whose middle is nearest, and a middle in another zone counts as 0.7 times `nativeRegionSize`
  farther away. So borders are drawn to where zones meet, but no area is stretched beyond that.
- **Size.** A quarter of the areas are leaders, and an area directly beside one in the same zone joins it. Leaders join nobody, so
  there are no endless chains. Wide uniform country has large regions that way, and varied country small ones.
- **Rivers and coasts.** Rivers and beaches count as the land around them, and so does the sea in cells with land in or next to them. Else
  a river would often end in the sea of another continent, for vanilla has cold seas beside temperate plains. Coasts attract no
  border themselves, because land and sea have different realms anyway.

Measured on vanilla's terrain with the usual size of 1200: 76 % of the edges between zones are borders, instead of 24 % by chance, and
about half of all borders lie on such an edge. The square root of a region's area is mostly 600 to 2300 blocks, and at most about 2800.
The rest of the borders are in uniform country, where only a larger `nativeRegionSize` makes them fewer.
`regionsFollowLandscape = false` turns all this off.

Operators can look at a region and change it, wherever they stand or for a rectangle:

```
/waterwildlife region
/waterwildlife region set east_asia
/waterwildlife region set europe swamp
/waterwildlife region set western_pacific -2000 -2000 2000 2000
/waterwildlife region reset
```

Without corners, the command changes the whole area around, with those that joined it. `inland`, `swamp`, `sea` or `cave` limits it to these waters; without
one, it covers all that suit the region. Fish that no longer belong there go at once, but not those that a player put there.
The choice is by cells of 256×256 blocks, goes before the seed, and is saved in `data/waterwildlife_regions.dat` of each
dimension (`world/ChosenRealms`).

## Ground, river mouths and runs

- **Ground.** Each column of water is coral, rock, soft ground or plants (`ecology/Ground`). `Habitat.over` names what a species
  prefers. It is a preference and never a must: where next to none of it is found, a species is 0.4 times as frequent beside
  others, and it settles over its ground where there is some. A water whose species all miss their ground is as full as any other.
- **River mouths.** Within 48 blocks of where a river meets the sea, both are `ESTUARY`; a beach with no ocean near it makes none. Species that live in rivers and on coasts, such as
  bull shark, mullet and eel, are at home there and more frequent than elsewhere; those of one side only stray in. Coastal species
  that are known to enter mouths but no rivers say so with `inMouths`.
- **Runs.** Salmon climb the rivers around the first quarter of the moon and the beluga sturgeon around the last, three days each
  (`ecology/Run`), which stand for autumn and spring because Minecraft has no seasons. They are then 1.5 times as frequent in rivers and
  mouths, and otherwise `spawning.salmonOutsideRuns` times. Lakes and seas keep theirs all the time.
- **Night.** Animals of the deep that rise at night also settle near the surface then.

The numbers here, apart from which species do it, are chosen for play and not measured.

## Populations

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
other mods work by themselves; [docs/supported-mods.md](supported-mods.md) lists the ones looked at. For the
rest there are tags that data packs can extend:

| Biome tag | Effect |
| --- | --- |
| `waterwildlife:climate/cold`, `temperate`, `warm`, `hot` | The land counts as 0.25, 0.7, 1.2 or 2.0, whatever its own temperature. For biomes whose temperature does not fit what they stand for, such as the mangrove swamp with that of plains. `warm` is for jungles, `hot` for savannas and deserts. |
| `waterwildlife:sea/frozen`, `cold`, `lukewarm`, `warm` | The sea counts as 0, 0.25, 0.75 or 1. `cold` and `warm` include the loaders' tags for cold and hot biomes, so most seas of other mods need no entry. |
| `waterwildlife:above_deep_sea` | Islands in the sky whose biome reaches down to the sea below: up to sea level, the water counts as deep sea. |
| `waterwildlife:lifeless` | No animal of this mod settles in its water, such as hot springs and dead seas. |

The animals are registered in the category `MISC`, the only one vanilla does not count, so they take no
room from cod, salmon or squid. Other mods that read vanilla's spawn lists do not see them.

## Events

Now and then something special happens in a water. The game says nothing about it: one sees the animals, hears water splash or finds the place.
`ecology/EventCalendar` works out from the seed, the day and the region of 64 blocks what happens where, so all players
of a server see the same and nothing is saved. `ecology/Occasions` chooses the animals among those that take part
(`Habitat.takingPartIn`), suit the water and are native there. `world/WaterEvents` brings them.

| Event | When | Where | What comes |
| --- | --- | --- | --- |
| Eel night | in rain, from dusk to dawn, two nights before until two after new moon | all rivers with eels | eels that swim down towards the sea |
| Spawning gathering | the three nights around full moon | always the same places, 8 % of the regions, if the ground fits | 12 groupers or trevallies, 16 giant cuttlefish, or 16 horseshoe crabs that come onto the beach at night |
| Jellyfish bloom | for four days | 12 % of the squares of 512 blocks | up to 24 jellyfish of one species in each region, at most 40 around a player |
| Bait ball | by day, for up to five minutes | 1 % of the regions, in water at least 10 deep | 64 small fish and up to two species that hunt them |
| Whale fall | for 16 days | one place in 80 % of the squares of 512 blocks, if there is deep sea with level ground | scavengers; after 40 % of the time only bones are left, which feed fewer |
| Rare visitor | for eight days | 1 % of the regions | one large animal of a neighbouring sea |

The numbers, places and times are estimates that suit a game: a real carcass lasts for months to years, its bones for decades. What happens at all is documented:

- Silver eels of Europe move less under a bright moon and more when rivers rise ([study of their runs](https://hal.science/hal-03347372)), although not every study finds the
  moon's effect. Japanese eels leave around new moon, often after a storm (Okamura and others 2002, MEPS 234:281-288), and New Zealand's in the dark
  phases after heavy rain ([NIWA](https://niwa.co.nz/node/103345)).
- Nassau groupers meet at the same places around the full moons of winter (MEPS 343:239-249), giant trevallies in summer around full moon (MEPS 621:185-197), and Atlantic horseshoe
  crabs lay their eggs on beaches at the high tides of full and new moon, more of them by night (USGS).
- Dusky and leopard groupers and giant cuttlefish gather in one season of the year, and no link to the moon is established for them. This mod
  has no seasons, so one moon stands for a year, as for the runs of salmon.
- Hagfish, sleeper sharks and grenadiers eat the soft parts of dead whales ([review](https://pmc.ncbi.nlm.nih.gov/articles/PMC6057991/)).

The animals at an event are settled ones with an `entity/Attendance`, which is saved with them. They count apart from the stock and from the populations of a water,
but fewer small fish settle around the player meanwhile (at least 40 % of them stay), so that the server has hardly more to do. Those lost are not replaced, except in
a ball and in a run, where up to twice as many follow. When an event is over, its animals leave once nobody sees them.
`entity/ai/BallGoal`, `AttendGoal` and `EelGoal` are what they do there. Hunters at a ball get hungry again after 10 to 35 seconds.
The dead whale is an entity that is never saved: the spawner lays it down again where it belongs.

After rain (`world/AfterRain`), hunters in fresh water get hungry again twice as fast, and fish bite up to half again as readily, for five minutes. How much is an estimate.

`/waterwildlife event list` names what happens within about 200 blocks, `/waterwildlife event start <event>` starts one in
the water where one stands, until `stop` or until the world is closed. The field guide notes which events a player has witnessed.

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
