# Several species in one go

For when the user asks for more than one species. The steps of `SKILL.md` stay the same; this file says what
runs side by side and what happens once for all. The aim: **build every species without starting the game,
then start one client and check them all in it.**

## Who does what

| Work | Who | When |
| --- | --- | --- |
| Facts | main session | first, for all species |
| Photos | main session, in the background | one species after another |
| Model, texture, animations | one Opus agent per species | each as soon as its photos are there, all side by side |
| Code, registries, texts, tests, docs | main session, for all species together | while the agents model |
| Icons, build, unit tests, game tests | main session | once, when all models are there |
| Check in the game | main session | once, one client for all species |
| Corrections | the agent that made the fish | collected, sent to all at once |

The registries, `Species`, the language files and the docs are lists that every species adds to. Only the main
session edits them, or the agents overwrite each other.

## 1. Choose and prepare

- If the user leaves the choice open, take species that live together in one region, preferably one that has few
  of ours, and mix common and rare ones, shoals and loners. Then one visit to one sea checks them all, and they
  form a community. The first batch had six.
- Settle ids, model lengths, face budgets and habitats of all species before the first agent starts, side by side
  in one table. Set how common they are against each other there, and against the residents of the same guild.
- Work on `master`, as "Where to work" in `SKILL.md` says. Only if other sessions work in the project, take a git
  worktree with its own branch in the scratch folder. Base it on `master`, or on the branch whose features the new
  species need, and then note the commit, for the later `git rebase --onto`. "Back to master" below ends it.
- If a species needs something shared, such as a new `SwimStyle`, the main session adds it once for all.

Fetch the photos in one loop in the background. **Not in parallel:** Wikimedia Commons answered six fetches at
once with HTTP 429, and no species got any photos. Later species of a loop can still get none. iNaturalist did not
refuse: `--only-inaturalist` fetches just its photos, and that loop may run beside the one for Commons.

```
for pair in "Amphiprion ocellaris=clownfish" "Zanclus cornutus=idol"; do
  python .claude/skills/add-species/scripts/references.py "${pair%%=*}" "<scratch>/refs/${pair##*=}" --most 24
done
```

A species is ready for its agent when one of its sheets shows an exact side view. Do not wait for the rest.

## 2. Start the agents

- Write what is the same for all into one file in the scratch folder, such as `brief-common.md`, from
  [model-brief.md](model-brief.md): project path, owned files, style, bones, animations, way of working, report.
  Each prompt then says "read that file first" and adds only the species: id, length, face budget, closest
  existing species, photo folder with the best numbers, what you saw, swimming, what is hard about it.
- Each agent owns only its generator script and its assets, and has its own preview folder. **No agent edits the
  shared modules** (`meshkit`, `paintkit`, `animkit`, `preview`, `raster`): a helper it needs goes into its own
  script. Move helpers that proved useful to several species into the modules after all agents are done, and
  compare checksums of all assets before and after.
- No agent runs Gradle, starts a game or commits.
- If a rule changes while agents work, send it to the running ones with `SendMessage`. Never start a second agent
  for the same fish.

## 3. Write the code meanwhile

Do "Write the species" for all species at once, except the step with `tools/items.py`, which needs the models. Estimate what comes from the model, such as
`bodyWidth` and the box, and mark it for yourself. A small script that adds the same entries for each species to the
registries and language files saves time and forgets none; run it once and read its diff. The text of each species in the
field guide is written by hand, in three languages; read them side by side, so that similar species are told apart.

Compile and run the unit tests as soon as the code is complete. That needs neither models nor the game.

## 4. When all models are there

1. Look at every agent's previews and send corrections now: a fault seen here costs no start of the game.
2. Put the measured values of the reports into `Species` and the boxes.
3. `python tools/items.py --names`, once.
4. `./gradlew spotlessApply build --parallel --continue`, `python .claude/skills/add-species/scripts/pages.py` for the
   texts of all species in all languages, then `./gradlew runGameTestServer --continue`. Read both
   `latest.log`s. What a game test can prove, such as a fish keeping to its home, need not be watched in the client.

If one species is far behind the others, finish the others without it rather than start the game for each.

## 5. One session in the game

One client, NeoForge, one check after the other, because they all use the same world:

```
python .claude/skills/add-species/scripts/clients.py start
python .claude/skills/add-species/scripts/habitat.py 9896 <name>,<name>,<name> --region indo_pacific --biomes lukewarm_ocean --at 3000,3032 --at 291,10798
for name in <name> <name> <name>; do python .claude/skills/add-species/scripts/look.py 9896 $name <scratch>/shots; done
python .claude/skills/add-species/scripts/clients.py stop
```

- Write down before the start what has to be seen, for all species, so that nothing needs a second start: right and
  wrong waters, night, shoals, hunting, special behaviour, hitboxes, names, pictures, pages of the field guide in English.
- In the right water, look at the community as a whole: does every species turn up, in the intended proportion, with
  room left for the residents and for vanilla fish? A rare species may need a second place.
- Do not stop at the first fault. Finish the list, then correct everything together, rebuild once and look again only
  at what changed.
- If other sessions work in the project, set `WILDLIFE_PORT` for every script to a free port other than 9896, such as 9894,
  and pass it as the port; Forge then takes the next one. Two sessions on one port once drove the same client, and both got
  false results: teleports nobody asked for, waters with an `area` of `{}`, a world that vanished.
- `start` refuses a port in use. The client there may belong to another session on this same project, which `stop`
  cannot tell from yours: only stop a client that you started.

## 6. Back to master, from a worktree

Sessions side by side all add to the same lists, so conflicts are normal. One session at a time brings its work back:

1. Commit, then rebase onto the current `master`.
2. In `Species`, the registries, the language files, the tests and the docs, keep the entries of both sides. Correct
   sentences that count or list species, in `CHANGELOG.md` and `README.md`.
3. Do not merge generated files by hand: take either side and run `python tools/items.py --names` again.
4. `./gradlew spotlessApply build` and the game tests, on the combined result. If both sides added to one guild and
   climate, check that water in the game again: they now share its room.
5. `git merge --ff-only <branch>` in the main checkout, if that is clean; otherwise leave the branch and tell the user.
   Then remove the worktree.

## 7. Finish

Finish as in `SKILL.md`, with one report for the batch: pictures of every species, and one table with the published facts,
the estimates and what is still weak. List what was left out for the user to decide. Then wait for feedback before the
next batch.
