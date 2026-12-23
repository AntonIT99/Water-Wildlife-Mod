# Agent instructions

Read `README.md` first for layout, build and model workflow. This file holds the rules.

## Scope

A vanilla+ mod: real aquatic animals that spawn naturally where they belong. Realism of behaviour,
habitat, size and strength comes before new mechanics. Some species are abundant, so weigh the cost of
AI per animal.

## Two versions, one branch

- Every feature works on both versions. A change is finished when `./gradlew build` passes, which builds
  and tests both.
- Write code in `common/`. It must not name a loader (`LoaderBoundaryTest` checks this) and must stay
  within Java 17.
- When an API differs, add a small class to `platform` in **both** modules with the same name and the
  same public methods, and call that. Keep gameplay rules out of `platform`.
- `platform/WildlifeConfig` must keep the same options, defaults and comments in both modules.
- GeckoLib's animation classes are in different packages on the two versions. Only
  `platform/AnimatedWaterAnimal` and `platform/PosedModel` may import them.
- Our fish are moved by `animation/Playback`, not by GeckoLib's controllers. Do not change GeckoLib
  itself with mixins: other mods use it too.
- Folder and JSON formats of recipes, loot tables, tags and biome modifiers differ between the versions.
  Generate such data per module; do not put it in `common/`. Biome tags are the exception: they
  are the same in both, and loaders' own tags go in as entries with `"required": false`.

## Species and texts

- To add or rework a species, follow `.claude/skills/add-species/SKILL.md`. Its scripts collect references,
  start and stop both clients, check the habitat and take pictures.
- Every text exists in English, German and French: `en_us`, `de_de` and `fr_fr`, all three in the same
  change (`TranslationTest` checks this). Use the common name people really use in each language.
- Every spawn egg shows the Latin name in its tooltip, untranslated, so that the creative search finds it.
- A species states facts in its `FishBiology`: lengths, length-weight relationship, speeds, shoaling. Size,
  health and speed follow from them. Name the source of the numbers.
- `maxLength` may be the greatest documented length of the species. Rare giants are welcome; do not leave them out, but
  never raise a limit artificially: no calculated or refuted lengths, and none that other sources contradict. State
  it with `withGiants`, which keeps them rare and the other fish at their usual sizes.
- Where male and female look clearly different, both appearances are part of the species, in the water, in the field
  guide and as an item. Research this for every species, and say so if there is no visible difference.
- Depth and food in the field guide are `FieldNotes`: published values only, never estimates.
- Every species names the realms it is native to (`Habitat.nativeTo`), without introduced populations. Spawning keeps to
  them, and the field guide shows them on its world map.
- Where it lives is its `Habitat`, never a vanilla spawn list or biome modifier. `README.md` explains the
  spawner. Keep `ecology` free of Minecraft and test its rules there.
- Check a change to spawning in the game: in rivers, still water and a wrong climate, beside vanilla fish.

## Testing in the game

- The build, the unit tests and the game tests always run on both versions. Checks by hand in a running game need only
  NeoForge, unless the change touches what differs: `platform`, access transformers, data or metadata of one module,
  or drawing and screens. Then look at just that part on Forge too. Behaviour, habitats, balance and pictures are shared
  code and need one version.
- Use `runClientBridge` and the ports in `README.md`. Check that `/health` answers for *this* project's
  client, for example by its `waterwildlife` source: another project's client may hold a port.
- Do not rebuild while a driven client is running; quit it through `/quit` first.
- `runGameTestServer` starts a dedicated server without a player. NeoForge's refuses to start until the
  mod has at least one game test, and Gradle still reports success: read
  `run/gametest/logs/latest.log`, not only the build result.
- One of our animals may cost at most as much as 1.5 vanilla cod. The game test for the server cost measures it; do
  not raise the limit to make it pass.
- `/world` needs `/leave` first when a world is open.
- When a script edits the config of a running game, write into the existing file in one go. Replacing
  or first emptying it can make Forge miss the change.

## Subagents

Subagents may be used in this project without asking.

- **Modelling and texturing go to an Opus agent** (`model: opus`) of its own: a new species' model, texture
  or animation, or a substantial rework of one. On two related fish its result came close to Fable's, for
  less money.
- Small corrections do not need one: a shifted UV, a colour tweak, a renamed bone, a changed size.
- Brief the agent with `.claude/skills/add-species/references/model-brief.md`, filled in completely.
- One agent per species, so model, texture and animation fit together. Two agents never edit the same files.
- Judge the result in the game, from several angles and beside a creature of known size, before
  accepting it. The agent's own report is not proof.
- The rules in this file apply to agents too; repeat the one on AI attribution if an agent commits.

## Conventions

- Allman braces, 4 spaces, as Spotless enforces: `./gradlew spotlessApply`.
- Comments explain why, in English.
- Never add AI attribution to commits or pull requests.
