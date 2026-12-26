# Water Wildlife

A vanilla+ Minecraft mod that adds real aquatic animals to the waters they belong in: rivers, lakes
and oceans. One `master` branch builds it for two versions.

| Module | Minecraft | Loader | Java | GeckoLib |
| --- | --- | --- | --- | --- |
| `neoforge-1.21.1` | 1.21.1 | NeoForge | 21 | 4.9 or newer 4.x |
| `forge-1.20.1` | 1.20.1 | Forge | 17 | 4.8 or newer 4.x |

GeckoLib is required on client and server.

## Building

```powershell
./gradlew build
```

Builds and tests both versions. The jars are in each module's `build/libs`. Prefix a task with a
module to run it for one version only:

```powershell
./gradlew :neoforge-1.21.1:runClient
```

```powershell
./gradlew :forge-1.20.1:runClient
```

## Layout

| Path | What is there |
| --- | --- |
| `common/` | Shared code, assets and tests. Compiled into both modules, once against each Minecraft. |
| `<module>/src/main/java/.../platform` | What differs between the versions. Both modules have the same class names here, so shared code can call them. |
| `gradle/shared.gradle` | Build logic both modules apply. |
| `tools/` | Helper scripts. |

`common/` is a source folder and not a Gradle module, because vanilla itself differs between the two
versions. IntelliJ assigns a shared folder to only one of the two modules, so its editor checks shared
code against one version; `./gradlew build` checks both.

## Documentation

| Page | What it explains |
| --- | --- |
| [Configuration](docs/configuration.md) | Every option of `config/waterwildlife-common.toml` |
| [Species](docs/species.md) | All animals with habitat, size and way of life, and how a species is described in code |
| [Special abilities and ways of life](docs/behaviour.md) | Venom, leaping, the deep, jellyfish, giants, defence, hunting and more |
| [Fishing, keeping, diving and the field guide](docs/gameplay.md) | What players do with the animals |
| [Spawning](docs/spawning.md) | How waters are settled, regions of the world, populations, and biomes of other mods |
| [Regions of the world](docs/regions.md) | What deserves a region, and which smaller parts of the world belong to a larger one |
| [Models and textures](docs/models.md) | How models, textures and animations are made |
| [Testing](docs/testing.md) | Unit and game tests, shaders, and driving a client from a script |
| [Releasing](docs/releasing.md) | How a version is published |
| [Supported mods](docs/supported-mods.md) | Other mods that were looked at |

[`AGENTS.md`](AGENTS.md) holds the rules for working on this project, and [`docs/mod-page.md`](docs/mod-page.md) is the text of the mod's page.

## License

Water Wildlife, code and assets alike, is licensed under
[Creative Commons Attribution-NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/)
(CC BY-NC 4.0). The full text is in [`LICENSE`](LICENSE). You may share and change it if you credit Wolff,
link the license, say what you changed, and do not use it commercially.

In addition, you may use the unmodified mod in modpacks, on servers, and in videos, streams and screenshots,
even if these earn money. Selling the mod or its assets, or using them in another paid product, is not allowed.

The underwater pictures in `textures/gui/scenery`, and the large ones in `tools/photos` and the browser version of the field guide, are an exception. They were taken with the texture pack
[LBPR Reload](https://modrinth.com/resourcepack/lb-photo-realism-reload) by 1LotS and the shader
[Photon](https://modrinth.com/shader/photon-shader) by SixthSurge, then made smaller, recoloured and blurred. Like that texture pack they are under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
