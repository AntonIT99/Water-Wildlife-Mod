# Testing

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

## Counting what a diver sees

```powershell
python tools/spawns.py --name before
```

measures how full the waters of usual worlds look, without a client. It starts four servers side by side, each with a fixed seed and a
diver in each of 13 kinds of water, and counts the animals around each while the diver waits and swims on: within 96, 48, 32 and 16 blocks, and
those in plain sight. The first run makes the land and takes about six minutes, later ones three. Run it before and after a change to
spawning, under two names, and put both side by side with `--compare before now`. It is no part of `check.py`: the numbers are to be judged,
and differences below a quarter can be chance.

`OccurrenceTest` covers what needs no world: that every species lives in a fair part of the waters that suit it.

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
coordinates, `waterwildlife.type_screen?text=` types into it, `waterwildlife.press_key?key=&modifiers=` presses a key by its GLFW numbers, `waterwildlife.scroll_screen?amount=` turns the wheel over the field guide, `waterwildlife.drag_screen?x=&y=&across=&down=&button=` drags from a place with a mouse button held, 0 for the left one, `waterwildlife.close_screen` closes it, `waterwildlife.export_guide?file=` writes the whole field guide into a file for its browser version, `waterwildlife.full_screen` makes the window cover the largest screen, `waterwildlife.camera?type=third_person_front` looks at the player from outside, `waterwildlife.hold_keys?keys=forward,sprint` keeps keys down until the next call, `waterwildlife.aquarium?block=&from=&to=&filled=&ground=&decoration=` builds an aquarium between two corners `x,y,z`, and `waterwildlife.hover_screen?x=&y=` shows it as if the pointer were there. The endpoints are described in the Test Bridge README.
