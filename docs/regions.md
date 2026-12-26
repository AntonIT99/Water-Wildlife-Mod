# Regions of the world

Every species is native to one or more realms (`ecology/Realm`), twelve lands for fresh water and twelve parts of the oceans. The comments there tell
the borders, `tools/world_map.py` draws them, and [Spawning](spawning.md#regions) says what the game does with them. This page describes
them, says what deserves a realm, and which smaller parts of the world still belong to a larger one.

## The lands

They hold the fresh water: rivers, lakes, swamps and caves. A land has every climate. The last column names the seas that its rivers flow into (`SHORES`).

| Realm | From where to where | Typical animals | Its seas |
| --- | --- | --- | --- |
| `EUROPE` | To the Urals and the Caucasus, with Asia Minor, Mesopotamia and Iran | Barbel, huchen, brown trout, olm; shares many fish, such as perch and zander, with Siberia | Eastern Atlantic, Mediterranean, Arctic |
| `SIBERIA` | From the Urals to Kamchatka, with Central Asia down to the Aral Sea, without the Amur | Siberian sturgeon, taimen, the oilfish of Lake Baikal; Pacific salmon in the east | Arctic, northwest Pacific |
| `EAST_ASIA` | From the Amur over Japan and China to the Red River | Many large carps, Chinese perch, medaka, giant salamander | Northwest Pacific, western Pacific |
| `SOUTH_ASIA` | From the Indus to the Irrawaddy, with Sri Lanka and the southern slopes of the Himalaya | Rohu, mahseers, zebrafish, Ganges river dolphin | Indian Ocean |
| `SOUTHEAST_ASIA` | From the Salween over the Mekong to Borneo, Bali and the Philippines | Mekong giant catfish, arowana, gouramis, fire eel, glass catfish; the fish of Inle Lake and of Lake Taal live in one lake only | Western Pacific, Indian Ocean |
| `EASTERN_NORTH_AMERICA` | East of the Rocky Mountains, to northern Mexico | Sunfishes and black basses, gars, bowfin, paddlefish, hellbender | Western Atlantic, Arctic |
| `WESTERN_NORTH_AMERICA` | From the Rocky Mountains to the Pacific, with Alaska | Pacific salmon and trout, white sturgeon, pupfish of the desert | Eastern Pacific, Arctic |
| `CENTRAL_AMERICA` | From southern Mexico to Panama, with the islands of the Caribbean | Livebearers such as swordtails, large hunting cichlids, tropical gar, Central American river turtle | Western Atlantic, eastern Pacific |
| `SOUTH_AMERICA` | From Colombia to Tierra del Fuego, with Trinidad | Tetras, piranhas, armoured catfish, electric eel, arapaima, river stingrays | Western Atlantic and eastern Pacific, in cool climates its own south; Southern Ocean |
| `AFRICA` | All but the great lakes of the east, with the Nile, the Levant, Arabia and Madagascar | Nile perch, tigerfish, electric catfish, Congo tetra | Eastern Atlantic, Mediterranean, Red Sea, Indian Ocean |
| `EAST_AFRICA` | The waters around Lakes Victoria, Tanganyika and Malawi | Hundreds of cichlids that live nowhere else, and the lakes' own sardines | Indian Ocean |
| `OCEANIA` | Australia and New Guinea, with the fresh water of New Zealand | Murray cod, rainbowfish, lungfish, pig-nosed turtle | Western Pacific, southern Australia, Southern Ocean |

## The seas

They hold coasts, open sea and deep sea. Some exist in part of the climates only, on the scale of `Habitat`, where 0.8 is that of plains. A species
may name such a sea only if it lives in that climate.

| Realm | From where to where | Climate | Typical animals |
| --- | --- | --- | --- |
| `EASTERN_ATLANTIC` | From Norway to South Africa, with the North Sea and the Baltic | all | Ballan wrasse, pollack, plaice, edible crab; shares many with the Mediterranean |
| `MEDITERRANEAN` | With the Black Sea | 0.4 to 0.9 | Ocellated wrasse, fried egg jellyfish |
| `WESTERN_ATLANTIC` | From Canada over the Caribbean to southern Brazil | all | Angelfish and parrotfish of the Caribbean, queen conch, striped bass, horseshoe crab |
| `INDIAN_OCEAN` | From Africa to the Andaman Sea and the outer shores of Sumatra and Java | from 0.4 | Powder blue tang, queen coris, coelacanth; shyshark, red steenbras and other seabreams off cool South Africa; shares many reef fish with the western Pacific |
| `RED_SEA` | With the Gulf of Aden and the coasts of Arabia | from 0.9 | Sohal surgeonfish, bluecheek butterflyfish |
| `WESTERN_PACIFIC` | From the Gulf of Thailand and tropical Australia to Hawaii and Polynesia | from 0.6 | The richest reefs of all: clownfish, mandarinfish, nautilus, box jellyfish |
| `NORTHWEST_PACIFIC` | From the East China Sea over Japan to Kamchatka | to 0.65 | Red seabream, Japanese spider crab, Nomura's jellyfish |
| `EASTERN_PACIFIC` | From Alaska to Ecuador | all | Kelp forests with garibaldi and rockfish; roosterfish in the tropics |
| `SOUTHERN_AUSTRALIA` | The cool coasts of Australia, with Tasmania and New Zealand | to 0.65 | Seadragons, giant cuttlefish, Port Jackson shark |
| `SOUTHERN_SOUTH_AMERICA` | The cool coasts from Peru around Cape Horn to Uruguay | 0.1 to 0.65 | Peruvian anchoveta in huge shoals, Argentine hake, Commerson's dolphin, southern king crab |
| `ARCTIC` | With the Barents Sea and Hudson Bay | to 0.35 | Narwhal, beluga, polar cod |
| `SOUTHERN_OCEAN` | Around Antarctica | to 0.35 | Icefish, toothfish, krill, colossal squid |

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
| Caribbean islands, fresh water | `CENTRAL_AMERICA` | Livebearers and a few cichlids, the Cuban gar, gobies that climb waterfalls |
| Galápagos | `EASTERN_PACIFIC` | Lies where warm and cold currents meet |
| Juan Fernández Islands | `SOUTHERN_SOUTH_AMERICA` | Lie off the cool coast of Chile; their spiny lobster lives nowhere else |

`INDIAN_OCEAN` begins at 0.4 because of the cool coast of South Africa. Its reef fish keep to warm water by their own `Habitat`.

## When a part becomes a realm

- The larger part keeps the old `Realm.key()`, for worlds are made with it.
- It gets a row in the tables above, and the larger part another border there.
- It needs its neighbours in `NEAR` and, for a sea, a land in `SHORES`; a shape in `tools/world_map.py`, a scene in `tools/scenery.py`, a name in three languages,
  and room in the contents of the field guide, which `pages.py` checks.
- Go through all species of the old realm and name the new one where it is their home.
- It borrows from its neighbours until it has a shoal of small fish and a predator in each kind of water. So plan these first.
