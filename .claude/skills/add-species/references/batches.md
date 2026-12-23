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
- Work where "Where to work" in `SKILL.md` says, and `sessions.py join` as soon as the ids are settled, before the
  first agent starts. It is no use to find out at the end that two sessions made the same fish.
- If a species needs something shared, such as a new `SwimStyle`, the main session adds it once for all. First see in
  `sessions.py list` whether another session builds it already: two once taught fish to rest on the bottom, each in
  its own way, and that had to be merged by hand. Ask that session to commit it on its own first, and base your branch on that
  commit. State what you change yourself with `--shared`; `join` again when that changes.
- Put shared code into a commit of its own, before the species. It is easier to rebase, and others can use it early.
- Create the worktree **before** the agents start, and give them its path. Whoever switches branches or stashes in a shared
  checkout takes their files away while they write. If it happened, compare each generator's output with the files it left.

Look whether the user has pictures of the species, and give them to the agent as `user.jpg`: that is the fish they expect.

Fetch the photos of iNaturalist first, with `--only-inaturalist`: it never refused, and most species can start with them.
Those of Wikimedia Commons follow in one loop in the background, **one species after another:** of four fetches at once
half came back with HTTP 429 and no photos, and even one by one it refuses now and then.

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
`bodyWidth` and the box, and mark it for yourself. Write one file in the scratch folder that describes all species, then let
`scripts/entries.py` put them into the registries, spawn eggs, renderers, language files and tables:

```
python .claude/skills/add-species/scripts/entries.py --example > <scratch>/batch.toml
python .claude/skills/add-species/scripts/entries.py <scratch>/batch.toml
```

Read its diff. By hand remain the tests, `CHANGELOG.md` and what is special about a species, such as sounds or a body plan.
Read the guide texts of similar species side by side, so that they are told apart.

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
  at what changed, with `look.py … --only`.
- Pass the port that `sessions.py join` gave you instead of 9896. Two sessions on one port once drove the same client, and
  both got false results: teleports nobody asked for, waters with an `area` of `{}`, a world that vanished.
- `start` refuses a port in use. The client there may belong to another session on this same project, which `stop`
  cannot tell from yours: only stop a client that you started.

## 6. Back to master, from a worktree

Land as soon as the batch is finished: every other batch that lands first makes the rebase longer. One session lands at
a time, in the order in which they asked. No messages are needed for that.

1. Commit. Then ask for your turn, in the background: `python .claude/skills/add-species/scripts/sessions.py turn`. It
   ends when the turn is yours. Do not ask before you are finished, for the others then wait for you.
2. While you wait, you can `rebase.py --onto <branch ahead of you>` and test that. If it lands unchanged, only step 5 is left.
3. `python .claude/skills/add-species/scripts/rebase.py`. It keeps the entries of both sides in the registries, language
   files, tests and tables, and writes generated files anew. It stops at what needs a decision, such as a sentence both
   sides changed, or code both built: settle that, `git add` it, and run the script again. Correct sentences that
   count or list species, and read the diff of `CHANGELOG.md` and `README.md`.
4. `./gradlew spotlessApply build --parallel --continue`, `pages.py`, then `./gradlew runGameTestServer --parallel --continue`,
   on the combined result. Commit what Spotless wrapped anew. Start the game again only if master brought species of your guilds and
   climate, which now share their room, or a change to spawning or the guide: one visit with `habitat.py` and one page do.
5. In the main checkout, if it is clean: `git merge --ff-only <branch>`. If it is not clean, tell the user whose changes
   are in the way, and `leave`, so that nobody waits for you.
6. At once: `sessions.py leave`. Then remove your worktree and branch.

If the turn does not come for long, `sessions.py list` says who has it. Ask that session, or the user; never delete
another one's entry. Entries whose worktree is gone vanish by themselves.

A test that fails here and passed before: first see whether Gradle was stopped from outside ("stop command received"), then
look for what the other batch brought. Do not run it again until it passes.

## 7. Finish

Finish as in `SKILL.md`, with one report for the batch: pictures of every species, and one table with the published facts,
the estimates and what is still weak. List what was left out for the user to decide. Then wait for feedback before the
next batch.
