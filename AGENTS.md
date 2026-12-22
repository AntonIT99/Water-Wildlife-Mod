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
  `platform/AnimatedWaterAnimal` may import them.
- Folder and JSON formats of recipes, loot tables, tags and biome modifiers differ between the versions.
  Generate such data per module; do not put it in `common/`.

## Testing in the game

- Use `runClientBridge` and the ports in `README.md`. Check that `/health` answers for *this* project's
  client, for example by its `waterwildlife` source: another project's client may hold a port.
- Do not rebuild while a driven client is running; quit it through `/quit` first.
- `runGameTestServer` starts a dedicated server without a player. NeoForge's refuses to start until the
  mod has at least one game test, and Gradle still reports success: read
  `run/gametest/logs/latest.log`, not only the build result.
- `/world` needs `/leave` first when a world is open.
- When a script edits the config of a running game, write into the existing file in one go. Replacing
  or first emptying it can make Forge miss the change.

## Conventions

- Allman braces, 4 spaces, as Spotless enforces: `./gradlew spotlessApply`.
- Comments explain why, in English.
- Never add AI attribution to commits or pull requests.
