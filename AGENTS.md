# Agent instructions

Read `README.md` first for layout and build. It links the pages in `docs/`, one for each topic: read those that your task touches.
This file holds the rules. New explanations go into the page of their topic, not into `README.md`.

## Scope

A vanilla+ mod: real aquatic animals that spawn naturally where they belong. Realism of behaviour,
habitat, size and strength comes before new mechanics. Some species are abundant, so weigh the cost of
AI per animal.

## Two versions, one branch

- Every feature works on both versions. A change is finished when `python tools/check.py` passes, which builds and
  tests both as far as the change can reach.
- Write code in `common/`. It must not name a loader (`LoaderBoundaryTest` checks this) and must stay
  within Java 17.
- When an API differs, add a small class to `platform` in **both** modules with the same name and the
  same public methods, and call that. Keep gameplay rules out of `platform`.
- `platform/WildlifeConfig` must keep the same options, defaults and comments in both modules.
- GeckoLib's animation classes are in different packages on the two versions. Only
  `platform/AnimatedWaterAnimal`, `platform/Remains` and `platform/PosedModel` may import them.
- Our fish are moved by `animation/Playback`, not by GeckoLib's controllers. Do not change GeckoLib
  itself with mixins: other mods use it too.
- Folder and JSON formats of recipes, loot tables, tags and biome modifiers differ between the versions.
  Generate such data per module; do not put it in `common/`. Biome tags are the exception: they
  are the same in both, and loaders' own tags go in as entries with `"required": false`.

## Several sessions at once

Often several sessions work here. Three rules come before everything else in this section:

1. **Never wait for another session.** Not for its commit, not for a clean checkout, not for its tests. Whoever is finished
   lands at once; whoever is not adapts later.
2. **Test only your own work, and only once.** A commit of another session is never a reason to run anything again.
3. **Finished means landed, reported, ended.** Do not stay to watch what others do.

How:

- Before you change anything, whatever the task, look with `git status` and `git worktree list` whether you are alone. If
  not, take a worktree with a branch of your own: "Where to work" in `.claude/skills/add-species/SKILL.md`.
- Land with `python .claude/skills/add-species/scripts/land.py`, and with nothing else before or after it: it tests your work if
  that has not been done, and if others landed meanwhile it only rebases and builds. If it stops, it is because of a decision in
  your own branch. Only if that was a conflict in Java code which you settled by hand, run `tools/check.py` once for it.
- If the main checkout is on a branch `unfinished-…`, somebody landed while you worked there. Your files are untouched:
  finish, commit and run `land.py`, which also puts that checkout back on `master`.
- If you need what another session is still building, take it from their branch if it is committed. If not, work on
  something else first or write the little you need. Whoever lands second joins the two.
- Never change, stash, commit or discard what is not yours, and stop no program of another session.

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
- Where it lives is its `Habitat`, never a vanilla spawn list or biome modifier. `docs/spawning.md` explains the
  spawner. Keep `ecology` free of Minecraft and test its rules there.
- Check a change to spawning in the game: in rivers, still water and a wrong climate, beside vanilla fish.

## Version and changelog

- Raise `mod_version` only once the current version has been released, that is, has a tag `v<version>`. Never raise it for a
  finished feature or batch of species.
- `changelogs/<version>.md` holds the notes of one release for both Minecraft versions, and is uploaded whole. All changes go into
  the file of the current `mod_version` until that is released. Raising the version starts a new file with the heading
  `# Water Wildlife <version>`. Notes of a released version stay as they are, except to correct an error.
- Keep it short: what a player would tell a friend, one line per topic. No lists of species; the mod page has them. Something
  that is new in this version gets no separate line for its fixes and changes.

## Testing

Testing is there to find faults, not to be repeated. It may not take longer than the work it checks.

- `python tools/check.py` decides what to run and remembers what has passed, for all worktrees together. Do not run
  `gradlew build` or `runGameTestServer` by hand instead, do not add `--all` to be safe, and never test again what is
  unchanged. `--quick` is for in between: some seconds, NeoForge only, no game. `--all` is for a release, a new Minecraft,
  loader or GeckoLib, or when the user asks.
- Check once, when a piece of work is complete, not after every file.
- Never check the same thing twice. Finish every edit, comments and source notes too, before the full check: it goes by the
  content of files, so a reworded comment in shared code brings all game tests back. Whatever small thing comes to mind after it
  has passed waits for the next change, unless it is a real fault. `--plan` says beforehand what an edit would cost.
- A test that fails is read, not repeated: `check.py` itself gives a test of behaviour one second try. If that passes
  it says UNSTABLE: go on, and name the test in your report. If the test covers what you changed, mend it. Never run a
  test in a loop to see how often it fails, unless mending that test is the task.
- Another session's commit is no reason to test anything or to start the game again, and an untested commit of others on
  `master` is not yours to test. `check.py` leaves it out by itself.
- A change to rules, documents or scripts alone needs no build and no test: commit and land.
- A new game test has a fixed outcome: put the animals where they need to be, look at one fact, and end as soon as it is
  seen. Prefer a unit test. Give it to a group in `dev/GameTestSelection` if the facts of any species can break it.
- Checks by hand in a running game need only NeoForge, unless the change touches what differs: `platform`, access
  transformers, data or metadata of one module, or drawing and screens. Then look at just that part on Forge too.
  Behaviour, habitats, balance and pictures are shared code and need one version.
- Look at the game in English only. `TranslationTest` and `pages.py`, which `check.py` runs, cover German and French.
- Use `runClientBridge` and the ports in `docs/testing.md`. Check that `/health` answers for *this* project's
  client, for example by its `waterwildlife` source: another project's client may hold a port.
- Do not rebuild while a driven client is running; quit it through `/quit` first.
- `runGameTestServer` starts a dedicated server without a player, in a flat world with a fixed seed. Gradle reports
  success even if it never started, so the result is in `run/gametest/logs/latest.log`; `check.py` reads it.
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
