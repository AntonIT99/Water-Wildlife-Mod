# Special abilities and ways of life

## Venom

`venom` in `FishBiology` says for how many seconds a prick by a species' spines poisons a player. Such a fish never attacks: it
pricks who swims into it or hits it with a bare hand. A weapon or a water bucket is safe. Like all poison it does not kill.
A ray lets itself be touched and stings only who steps on its back or hits it with a bare hand.

The spines of sea urchins (`BodyPlan.isSpiny`) are only sharp: stepping on one, or hitting it with a bare hand, costs half a heart (`urchinSpines`) and poisons nobody.
Anything worn on the feet protects them.

The venom of a snake (`BodyPlan.SEA_SNAKE`, `SEA_KRAIT`) is in its teeth: touching it is harmless, and it bites only in defence (`withDefence`). The bite hardly
hurts, but poisons for `venom` seconds, slows for twice and weakens for four times as long. `animalsBite` applies to it.

`withPoison` is for flesh that is poisonous: no hunter takes such an animal, and it cannot be cut into fillets. Touching it does nothing.

## Electric shocks

A species with `Stun.shock` in its `FishBiology` defends itself with its electric organs: it shocks who touches it, and whoever strikes it in the
water from within 3 blocks, for water conducts and a sword is no help. The shock costs half a heart for every 200 V, less from one that is
shorter than usual, and makes the muscles fail for two seconds. `animalsBite` and `biteStrength` apply to it as to bites. It is never
aimed at players, and what stuns its prey does not reach them. See "Hunting" for that.

## Shooting at insects

`withSpit` says from how far away a species shoots insects off plants. It rises to the surface below leaves, flowers, vines, mangrove roots or
sugar cane, takes aim, spits a jet of water and snaps up what falls (`entity/ai/SpitGoal`). After a miss it tries again, three times at most.
The farther the target, the more often it misses. The insects are only drawn: no animal, player or block is ever hit.

## Cleaning

A species `withCleaning` picks parasites off larger fish. It looks for one within 8 blocks that is at least one and a half times as long as itself
and calls it (`entity/ai/CleanGoal`). The other comes, holds still for 10 to 25 seconds, regains half a heart and stays away for three minutes
(`entity/ai/PoseGoal`). Hunters come too, and hunt nothing meanwhile. No hunter eats a cleaner. Fish that cannot stop, lie on the bottom or live
in a burrow do not come, and neither do giants.

## Holding on

`withCling` in `FishBiology` lets a species hold on to a larger animal with its sucker (`biology/Cling`, `entity/Grip`,
`entity/ai/ClingGoal`). Every five seconds a free one looks for a host within ten blocks, swims there and is carried along until its time is up. It
is a passenger of the host, as in vanilla, so the host carries it without searching and the client gets its place for nothing. Nobody hunts it
there, and it does not swim, eat or sleep. The species needs an animation `hold`, in which the sucker stays still.

- `Cling.ride`: below the belly of large fish, rays, turtles and whales, with the sucker on top of the head. It does no harm, and no hunter
  eats it.
- `Cling.feed`: at the flank of fish, with the sucker around the mouth. It takes blood as it lets go, never below half the health of its
  host, and leaves kept fish alone. In rivers it does not feed: lampreys that climb to spawn no longer eat.

Neither holds on to players, to animals that lie, creep or drift, or to one of its own kind. It lets go when it is hurt, or when its host leaves
the water or dies. Whether they do it at all, how many share a host and how much blood they take is in the config, `holdingOn`.

## Escorting

`withEscort` in `FishBiology` lets a species swim along with a much larger animal (`biology/Escort`, `entity/ai/EscortGoal`), as the pilot fish does:
large sharks that never stop, whale sharks and their like, rays and turtles that swim. Only the leader of a shoal looks for one, every five to fifteen
seconds within 16 blocks, and keeps beside its flank. The others follow their leader as ever, so an escort costs hardly more than a shoal. Those it
could escort do not eat it, other hunters do. The config, `escorting`, turns it off.

## Leaping

`withLeap` in `FishBiology` makes a species leap out of the water when startled (`biology/Leap`, `entity/Leaping`): by a player, by a blow, or by
the oars of a boat within five blocks, which other fish do not mind. It says what part of them leaps and how high at most. The rest follows from the
length and the greatest speed, for a fish leaves the water no faster than it swims. It leaps only where the arc is free and ends in water, never
in a tank, and neither hurts nor pushes anyone.

`withClimb` lets a species leap up waterfalls (`biology/Climb`, `entity/ai/ClimbGoal`, `entity/ai/Waterfall`): so many times its length and
so many metres high at most, as measured. Now and then it looks for falling water within eight blocks that ends in water and comes over an edge
it can reach, swims there and tries up to six times. A step of one block is easy for all four species, one of two blocks for most sockeye salmon
and larger trout, one of three only for large rainbow trout, and brook trout stay below two. There has to be a block of air above
the upper water. Kept fish do it too if both waters are one tank.

`withClimbing` is for small fish that hold on to the rock instead (`entity/Climbing`): so many of their lengths per second, up to so many metres. They swim
through the falling water to the rock behind it, turn their nose up and creep to the edge and over it. There has to be solid rock all the way. Whatever frightens
them, or water that stops falling, makes them let go. The posture is `CLIMBING`, the movement `climb`, drawn as if the fish lay on level ground.

## The deep

`swimLevel` says where between surface and bottom a species swims. `DEEP` ones stay as far below the surface as `highest` in their
`Habitat` says, `DEEP_BY_DAY` ones too, but at night they rise into the upper nine blocks (`entity/ai/CruiseGoal`). Minecraft's deep
oceans have some 30 blocks of water where nature has thousands of metres, so the lower half of that is their deep sea.

Where `withSmallMales()` meets a `maleLength` below the size at which others are grown up, the males are dwarfs, as in the anglerfish:
every other animal is one, and nothing is of a length in between.

## Jellyfish

A `DRIFTING` animal goes where the water goes (`entity/ai/Currents`), only holds its depth and never sleeps. A `FLOATING` one lies
on the surface. Neither flees, takes a bait or gives meat. Only hunters whose `FieldNotes` name `JELLYFISH` eat them, which so far is the leatherback.

Besides a `JELLYFISH` two more body plans drift. `PLANKTON` is as translucent, but has no bell: comb jellies, sea angels and pyrosomes, whose length is
their height. A `SEA_SLUG` lies on its back under the surface, is not translucent, and no hunter eats it. `BodyPlan.drifts` and `isJelly` tell them apart.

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

## Lying, crawling and shelter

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
no angler catches one, because turtles are protected. Of other animals it eats only crabs, or jellyfish if its `FieldNotes` name them. Its place to breed is `LAND`, which no tank offers.
A `NEWT` is any salamander. It is spared too and walks on land in the same way. Those that breathe through gills or skin all their life get no `breathInterval`.
A turtle that is `RESTING` lies in wait: the alligator snapping turtle opens its mouth in the movement `rest`, where a worm on its tongue lures fish.
A `MANATEE` is spared as well, beats its paddle up and down and breathes through the nostrils on its snout with `AirGoal`, like a turtle. On land it lies
helpless without suffocating.
A `SEA_SNAKE` is spared, breathes air and does not suffocate on land, but lies helpless there. A `SEA_KRAIT` crawls there as a turtle does.

A `CRAYFISH` and a `PRAWN` walk over the bottom (movement `crawl`, with `rest` when they stand) and shoot away with the tail ahead (`jet`), as cuttlefish and
`SQUID` do, but without ink. Only hunters whose `FieldNotes` name crustaceans take them. A crayfish finds back to the water from land, a prawn lies helpless.
A `SAND_PRAWN` is a prawn that rests dug into soft ground, as a cuttlefish does (movement `buried`). `withDigging` gives a fish the same habit.

A `SWIMMING_CRAB` is no walker either, but a `WildFish` measured by the width of its shell. It goes with one side ahead: its movements `crawl`, `swim` and `dart` turn the
model, so the code knows nothing of it. With `Defence.WARNS` it raises its claws first.

The length of a `NAUTILUS` and of an `ARGONAUT` is that of the shell. Both shoot away with the shell ahead, the argonaut behind ink. A `CIRRATE`, that is a
vampire squid or a dumbo octopus, rows with its fins, mantle ahead, and has no ink. A hunter whose `FieldNotes` name `CEPHALOPODS` first, such as the
sperm whale, takes nothing else.
`BodyPlan.walksOnLand`, `hasLegs`, `hasInk`, `fleesBackwards`, `digs` and `isCrustacean` say which plan does what.

`withAshore` is for those that leave the water by themselves (`entity/ai/AshoreGoal`): `BASKING` by day in fair weather, `WET_NIGHTS` after dark in the rain,
`RESTING` at any time, for about half of its life.
They stay on the bank for one to four minutes, up to four blocks from the water, and go back at once if something frightens them. Those that somebody keeps stay in.
`CLINGING` is for a fish that has no legs: it creeps up rock beside the water (`entity/ai/RockGoal`, `RockWall`) until its tail is out, holds on there for as long and
lets itself drop. It needs rock that goes on for a block above the surface, not sand or earth, and does not suffocate meanwhile.
The length of a `RAY` is the width of its disc; the tail comes on top of that. Hunters judge it by its weight, as they do crabs.

## Walking

Every animal extends `entity/WildAnimal`: what it is, how it fares, what a player can do with it. Those that swim add `WildFish`, those that
walk `WildWalker`. The length of a `CRAB` is the width of its shell. `WALKING` animals go straight to a place with the nearer side ahead and
climb what is in between (`entity/ai/WalkControl`), without looking for a path. At night or in the rain wild ones walk up to four blocks
ashore for one to three minutes (`StrollGoal`), never out of a tank. They run from players, back into the water if they are on land, and
raise their claws at one who stays close (`ScuttleGoal`). They need no air and do not come to a bait. A hunter takes a crab only if its
`FieldNotes` name crustaceans, and by weight: 5 cm of shell count as a fish of 16 cm.

`BodyPlan.gait` says how the others that walk set their body to their way: `SIDEWAYS` as a crab, `AHEAD` with a slow turn towards the goal, or `ANY`, in any
direction without turning. Only a `CRAB` whose habitat has a `COAST` and begins at a depth of one block goes ashore (`WildSpecies.goesAshore`); a snow crab and all other plans stay under water.

- `STARFISH`, `URCHIN` and `SEA_CUCUMBER` creep (`BodyPlan.creeps`): they flee from nobody. They cover less in a tick than vanilla moves anything, so
  `WildWalker.travel` saves their steps up. No hunter takes starfish and sea cucumbers. With `venom`, a starfish pricks whoever steps on it or grabs it.
- A `SEA_SPIDER` creeps too, on eight long legs. Its length is their span, it is hard to the touch, and nothing hunts it. Its movement `walk` is drawn for its cruise
  speed, so `SPEED` in its generator has to be the same as in its `FishBiology`. `WildWalker` takes the average speed of its feet, turning included, for each step is tiny.
- `HORSESHOE_CRAB` and `ISOPOD` run from players as crabs do, but have no claws to raise.
- A `HERMIT_CRAB` stays where it is and draws back into its shell (`WithdrawGoal`, movement `hide`). It looks out again three to ten seconds after the danger is over.
- A `SEA_SNAIL` creeps as a starfish does, but head first, and withdraws like a hermit crab. It stays in its shell out of the water and in the grip of a hunter, too.
  Its length is that of the shell, its weight that of the soft body. With `venom` it stings whoever touches it, from any side.

A `SCALLOP` is no walker but a `WildFish` with `SwimStyle.RESTING`: it lies on the bottom and claps its valves to swim off.

`BodyPlan.foodClass` says which `Food` has to be among the `FieldNotes` of a hunter that takes such an animal: crustaceans for all that have legs and a shell,
sea urchins for urchins, molluscs for scallops and snails. A hunter whose notes name neither fish nor cephalopods takes nothing else (`WildSpecies.huntsFish`), as wolffish,
triggerfish, seabreams and most wrasses. An urchin counts by its weight (`lengthAsPrey`): one of 4 cm is as large a bite as a fish of 14 cm.
What creeps cannot notice a strike, so `HuntGoal` lets the hunter pick it up without a dash. It bends down to all that sits on the bottom.
Nothing pushes what creeps out of its place: tube feet hold on to the rock.

## Breathing air

`breathInterval` in `FishBiology` says how many seconds a species that needs air stays under between two breaths, three times as
long at its time of rest. It then
rises until its mouth is out of the water, gulps and goes down again (`entity/ai/AirGoal`). Under ice or a roof it tries
again every ten seconds, but it does not drown: a player's building should not kill animals unseen.

A whale (`BodyPlan.WHALE`, set by `withBlow`) breathes through the hole on its head instead: it rises while it swims on, blows three to five times and
dives (`BlowGoal`), and bears away where a bank is before it. `biology/Blow` says where the hole is, how high the blow rises and whether it leans forwards and to the left.

## Long animals in rivers

River dolphins and manatees are not huge, but too long for a brook. `Habitat.inWaterAsWideAs` says how wide deep water has to be in both directions. The
spawner sets them down only there, turned so that they lie in the water from snout to tail, and a region without such water has none. They swim as giants do
(`WildAnimal.needsOpenWater`): to places that their whole body reaches, without looking for a path. The Ganges river dolphin swims on its side (movement `side`)
wherever more than two blocks of water are above it, and turns upright near the surface to blow.

## Giants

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

## Defence

No animal goes after players. `defence` in `FishBiology` says what one does to somebody who hurts it from within four body lengths or 6 blocks, or
keeps close to it for two seconds while it flees: with `BITES` it bites once and makes off, with `WARNS` it warns whoever
corners it first, and bites at once only when it is hurt (`entity/ai/DefendGoal`). It also warns a player who rushes at it faster than one swims without sprinting, within 4 blocks, or 7 if
it has no way out. Its movement is then `threat`; after two seconds it bites whoever is still within 2 blocks. Whoever backs off is left alone. After a bite it
only flees for half a minute. How strong a bite is follows from its mass (`FishBiology.bite`), and the game adds the difficulty. Give a species a
defence only if a source tells of it.

With `CURLS` one does not harm anybody: cornered or hurt, it lies down on the bottom and curls into a ring with its tail over its eyes, too bulky to
swallow (`entity/ai/CurlGoal`). The posture is `CURLED`, the movement `curl`.

## Hunting

A species with `Hunting` in its `FishBiology` eats other fish of this mod that fit its mouth, its own kind included.
Only a hungry one looks for prey, within 10 blocks or, if it lies on the bottom, 2.5, and it tries another place more
often than a sated one. It swims up, creeps the last stretch, strikes from about its own length away, a lionfish or gar
from a third of it, holds the catch crosswise, turns it round and swallows it head first. In 2 to 5 of 10 strikes,
as `Hunting` says for each species, the prey notices in time and darts aside; then the hunter waits for half a minute.
Everything it could eat nearby flees. One of a shoal lets its prey go when that would take it more than 11 blocks
away from its leader.

A species with a `Stun` stuns its prey before it takes it, with a shock, with its tail as the orca and the common
thresher, with its saw as the largetooth sawfish, or as a mantis shrimp with its clubs (`Stun.claw`). All but the clubs hit
those close to the prey too. None of them can dart aside or flee until it is over. A giant only hunts where the way to its prey is clear for its whole body, and
lets it go when that takes it more than three body lengths from its leader.

How long a meal lasts follows from both weights and the daily ration: a roach of 18 cm keeps a pike of
60 cm for two and a half days. Hunger is saved with the animal and only runs while it is loaded. A new hunter
starts as one that has eaten within the last day. No meal lasts less than two minutes, or a school of dolphins would empty the sea around a player.

A species without `Hunting` whose `FieldNotes` name `STARFISH`, so far the harlequin shrimp and Triton's trumpet, feeds on starfish that share a realm with it (`entity/ai/StarfishGoal`). A hungry
one walks up to a starfish within 6 blocks and stays at it for a minute, in which the starfish keeps still. That costs the starfish as much of its
health, which does not heal, as the eater has of its length, but at least a third. So a triton eats up one no longer than its shell, and a large one dies of the third meal at the latest. Others of its kind within 2 blocks share it. Each feeds every three days at most and leaves kept starfish alone. Whoever drives it off saves the starfish. `feeding.animalsEatStarfish` in the config turns it off.

Named fish and those with `PersistenceRequired` are never prey. Players and vanilla fish are not either, and
eaten fish leave no drops.
