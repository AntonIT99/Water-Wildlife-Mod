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
| [Biomes O' Plenty](https://modrinth.com/mod/biomes-o-plenty) | By source | By source | Hot springs hold no animals |
| [Oh The Biomes We've Gone](https://modrinth.com/mod/oh-the-biomes-weve-gone) | By source | By source | Bayou, cypress and white mangrove biomes count as warm; the Dead Sea holds no animals |
| [Terralith](https://modrinth.com/mod/terralith) | By source | Unchecked | Nothing by tag; its caves no longer affect the climate |
| [Regions Unexplored](https://modrinth.com/mod/regions-unexplored) | Unchecked | By source | Marsh, redwoods, sparse redwoods, clover plains and flower fields count as temperate |
| [Nature's Spirit](https://modrinth.com/mod/natures-spirit) | By source | By source | Tundra counts as cold |

Checked in December 2026. Not looked at yet: Tectonic, William Wythers' Overhauled Overworld.

## Dimensions

Animals settle only in the Overworld. The config option `spawning.additionalDimensions` adds dimensions of other mods by
their id. None has been looked at yet, so their climate may need correcting by tag.

## Keeping this list

Update it in the same change that adds or corrects a mod's biomes in
`common/src/main/resources/data/waterwildlife/tags/worldgen/biome`, and set a version to *Tested* only after a
check in the game, naming the mod version tried.
