# Supported mods

Mods whose biomes get the right animals. None of them is required. Support comes from the biome tags the
mods ship, and from this mod's own tags where a biome needs correcting (see *Spawning* in the
[README](../README.md#spawning)).

**Status**

- **Tested**: seen working in the game.
- **By source**: the mod's published biomes and tags fit our rules, but nobody has tried it in the game.
- **Unchecked**: no public source found for this version.

| Mod | Forge 1.20.1 | NeoForge 1.21.1 | What we correct |
| --- | --- | --- | --- |
| [Biomes O' Plenty](https://modrinth.com/mod/biomes-o-plenty) | Tested (19.0.0.96) | Tested (21.1.0.14) | Dryland, lush desert, lush savanna and scrubland count as hot, the fungal jungle as warm; hot springs hold no animals |
| [Oh The Biomes We've Gone](https://modrinth.com/mod/oh-the-biomes-weve-gone) | By source (1.8.3) | Tested (2.6.4) | Savannas, red rocks and badlands count as hot, bayou, cypress, white mangrove and fragment jungle as warm; the Dead Sea holds no animals |
| [Terralith](https://modrinth.com/mod/terralith) | Tested (2.5.4) | Tested (2.6.2) | Dry savannas and shrublands count as hot; the sea below the islands in the sky is sea, as warm as their season |
| [Regions Unexplored](https://modrinth.com/mod/regions-unexplored) | Tested (0.5.6) | Tested (0.6.3) | Marsh, fen, redwoods, meadows, flower fields and mauve hills count as temperate |
| [Nature's Spirit](https://modrinth.com/mod/natures-spirit) | Tested (2.2.5) | Tested (2.4.3) | Sugi forests, flower fields and white cliffs count as temperate, tropical woods as warm, cedar thicket and xeric plains as hot, tundra as cold |

*Tested* means that the mod loads beside ours and that a few of its biomes were visited; every biome was compared with
our rules by `tools/biomes/survey.py`. Seas of all these mods are told apart by the loaders' tags for hot and cold biomes.

Not every pair of biome mods works together: Oh The Biomes We've Gone 2.6.4 with the other three, without Terralith, ends a
new world with a *feature order cycle*. That is between those mods. On Forge it does not start in this project's
development runs, which says nothing about the released game.

Checked in December 2026. Not looked at yet: Tectonic, William Wythers' Overhauled Overworld.

## Dimensions

Animals settle only in the Overworld. The config option `spawning.additionalDimensions` adds dimensions of other mods by
their id. None has been looked at yet, so their climate may need correcting by tag.

## Keeping this list

Update it in the same change that adds or corrects a mod's biomes in
`common/src/main/resources/data/waterwildlife/tags/worldgen/biome`, and set a version to *Tested* only after a
check in the game, naming the mod version tried.

`python tools/biomes/survey.py` lists how we see each biome, and `runClientBiomes` opens a world with them, see *Playing with
other mods' biomes* in the [README](../README.md). The versions are pinned as `biome_mods` in each module's `gradle.properties`.
