# Regions of the world

Every species is native to one or more realms (`ecology/Realm`), twelve lands for fresh water and twelve parts of the oceans. The comments there tell
the borders, `tools/world_map.py` draws them, and [Spawning](spawning.md#regions) says what the game does with them. This page says what deserves a realm,
and which smaller parts of the world still belong to a larger one.

## What deserves a realm

What counts is how many species live there and nowhere else: all its species times the share found nowhere else. A share alone says little. Easter Island
has a quarter of its fish for itself, but that is 37 species. Judge by the real world, and not by the species that the mod happens to have: those
become more.

The climate counts too. Where it keeps two parts apart anyway, as with the North Sea and Morocco, one realm is enough. Where it does not, as with the
Arctic and the Antarctic, there are two.

A border is never sharp. A species that only just reaches a second realm, such as one of the western Pacific that is also found in the Andaman Sea,
names only the one that is its home.

## Smaller parts of the world

They have animals of their own, but not enough for a realm. **Take them into account whenever new species are proposed**: their animals are welcome, and name the
realm in the middle column.

| Part of the world | Belongs to | What lives there |
| --- | --- | --- |
| Southern Africa, from Namibia to Mozambique | `INDIAN_OCEAN`, its west coast `EASTERN_ATLANTIC` | About 2,000 species, 280 of them nowhere else: the largest one here, and the first to become a realm |
| Hawaii | `WESTERN_PACIFIC` | 736 coastal species, about 150 nowhere else |
| Caspian Sea with its rivers | `EUROPE` | About 160 species, 100 nowhere else if subspecies count |
| Madagascar, fresh water | `AFRICA` | 90 species, 87 nowhere else |
| New Zealand | the sea `SOUTHERN_AUSTRALIA`, fresh water `OCEANIA` | 270 coastal species, about 68 nowhere else |
| Brazil, the reefs | `WESTERN_ATLANTIC` | 356 species, about 64 nowhere else |
| Polynesia and Easter Island | `WESTERN_PACIFIC` | Easter Island 146 species, about 37 nowhere else |
| Lake Baikal | `SIBERIA` | 33 species nowhere else, and the only seal of fresh water |
| Ascension and Saint Helena | `EASTERN_ATLANTIC` | 111 species, about 23 nowhere else |
| New Guinea | `OCEANIA` | Rainbowfish and gudgeons, many in a single lake |
| Caribbean islands, fresh water | `CENTRAL_AMERICA` | Livebearers and a few cichlids |
| Galápagos | `EASTERN_PACIFIC` | Lies where warm and cold currents meet |
| Juan Fernández Islands | `SOUTHERN_SOUTH_AMERICA` | Lie off the cool coast of Chile |

`INDIAN_OCEAN` is warm only, from 0.6 on. The first species of the cool coast of South Africa needs it to begin at about 0.4.

## When a part becomes a realm

- The larger part keeps the old `Realm.key()`, for worlds are made with it.
- It needs its neighbours in `NEAR` and, for a sea, a land in `SHORES`; a shape in `tools/world_map.py`, a scene in `tools/scenery.py`, a name in three languages,
  and room in the contents of the field guide, which `pages.py` checks.
- Go through all species of the old realm and name the new one where it is their home.
- It borrows from its neighbours until it has a shoal of small fish and a predator in each kind of water. So plan these first.
