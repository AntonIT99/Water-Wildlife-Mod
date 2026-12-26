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
  form a community. The first batch had six. Look into `docs/regions.md` too: parts of the world without a region of their own, such as
  Madagascar or Hawaii, have animals worth proposing.
- Settle ids, model lengths, face budgets and habitats of all species before the first agent starts, side by side
  in one table. Set how common they are against each other there, and against the residents of the same guild.
- Work where "Where to work" in `SKILL.md` says, and `sessions.py join` as soon as the ids are settled, before the
  first agent starts. It is no use to find out at the end that two sessions made the same fish.
- If a species needs something shared, such as a new `SwimStyle`, the main session adds it once for all. First see in
  `sessions.py list` whether another session builds it already: two once taught fish to rest on the bottom, each in
  its own way, and that had to be merged by hand. If it is committed there, base your branch on that commit. If not, do
  not wait for it: begin with the species that do not need it, or agree by message which of you builds it. State what you change yourself with `--shared`; `join` again when that changes.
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

Read its diff. By hand remain the tests, `changelogs/` and what is special about a species, such as sounds or a body plan.
Read the guide texts of similar species side by side, so that they are told apart.

`python tools/check.py --quick` as soon as the code is complete. That needs neither models nor the game.

## 4. When all models are there

1. Look at every agent's previews and send corrections now: a fault seen here costs no start of the game.
2. Put the measured values of the reports into `Species` and the boxes.
3. `python tools/items.py --names`, once.
4. `python tools/check.py`, once for the whole batch: build, unit tests, the texts of all pages and the game tests that
   species can break. What a game test can prove, such as a fish keeping to its home, need not be watched in the client.

If one species is far behind the others, finish the others without it rather than start the game for each.

## 5. One session in the game

One client, NeoForge, one check after the other, because they all use the same world:

```
python .claude/skills/add-species/scripts/clients.py start
python .claude/skills/add-species/scripts/habitat.py 9896 <name>,<name>,<name> --region western_pacific --at 3000,3032 --at 291,10798
python .claude/skills/add-species/scripts/look.py 9896 <name>,<name>,<name> <scratch>/shots --only single,hitboxes,guide
python .claude/skills/add-species/scripts/look.py 9896 <unusual name> <scratch>/shots --only sizes,shoal,land
python .claude/skills/add-species/scripts/clients.py stop
```

- Write down before the start what has to be seen, for all species, so that nothing needs a second start: right and
  wrong waters, night, shoals, hunting, special behaviour, hitboxes, names, pictures, pages of the field guide in English.
- Section 4 of `SKILL.md` says how much to look at: one right and one wrong water, three kinds of pictures, contact sheets. A
  batch of 32 species once took 256 pictures and four worlds, and half of that would have found the same faults.
- In the right water, look at the community as a whole: do several of the new species turn up, with room left for the residents
  and for vanilla fish? In a large batch the seed always leaves some out. Do not search other worlds for them.
- Do not stop at the first fault. Finish the list, then correct everything together, rebuild once and look again only
  at what changed, with `look.py … --only`.
- Pass the port that `sessions.py join` gave you instead of 9896. Two sessions on one port once drove the same client, and
  both got false results: teleports nobody asked for, waters with an `area` of `{}`, a world that vanished.
- `start` refuses a port in use. The client there may belong to another session on this same project, which `stop`
  cannot tell from yours: only stop a client that you started.

## 6. Back to master, from a worktree

Land as soon as the batch is finished: every other batch that lands first makes the rebase longer. Commit, then in the
background:

```
python .claude/skills/add-species/scripts/land.py
```

It runs `tools/check.py` on your work if that has not passed yet, rebases, keeps the entries of both sides and moves `master`
forward. If others landed meanwhile, the result is only built, with its unit tests. Never repeat game tests because of that.

- It stops at what needs a decision, such as a sentence both sides changed or code both built. Settle that, `git add` it
  and run it again.
- Read the diff of `changelogs/`, `docs/` and `README.md` for sentences that count or list species.
- **Do not start the game again**, and do not take pictures again, because others have landed. The only reason is a
  conflict in code for spawning, behaviour or the guide that you settled by hand: then look at just that.
- A unit test that fails only after the rebase: look for what the other batch brought.
- Unfinished changes in the main checkout do not hold you up. If they are in the same files, they stay as they are on a
  branch of their own, and whoever works there lands later. Name that branch in your report.

Then remove your worktree and branch.

## 7. Finish

Finish as in `SKILL.md`, with one report for the batch: pictures of every species, and one table with the published facts,
the estimates and what is still weak. List what was left out for the user to decide. Then wait for feedback before the
next batch.
