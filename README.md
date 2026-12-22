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

## Configuration

`config/waterwildlife-common.toml`, read again whenever it is saved:

| Option | Default | Effect |
| --- | --- | --- |
| `spawning.disableVanillaFish` | `false` | Stops cod, salmon, tropical fish and pufferfish from spawning naturally. Existing fish, spawn eggs, buckets, spawners and commands are unaffected. |

## Models and textures

Models are GeckoLib models and may mix cubes with free-form meshes of triangles and quads. In
Blockbench, use a Bedrock entity model with the **Meshy** plugin, and export the geometry to
`common/src/main/resources/assets/waterwildlife/geo/entity/<name>.geo.json`. No editing is needed: the
build converts the mesh to the form GeckoLib reads, and `MeshModelFactory` turns it into drawable faces.

- Model at real size, 16 units to the block: a 30 cm perch is 4.8 units long.
- Detail comes from the texture, not from scaling. A texture may have any resolution, whatever the size
  of the model; the prototype puts 256×128 pixels on a 30 cm fish.
- A mesh belongs directly in the bone that moves it.
- Every face is shaded flat, as on Minecraft's own models.

`prototype_fish` demonstrates all of this. It exists in development runs only
(`/summon waterwildlife:prototype_fish`), and `tools/make_prototype_fish.py` generates its files.

## Driving a client from a script

Both modules integrate the sibling Test Bridge projects:

```powershell
./gradlew :neoforge-1.21.1:runClientBridge
```

```powershell
./gradlew :forge-1.20.1:runClientBridge
```

NeoForge listens on port 9896 and Forge on 9897, so both can run at once and neither collides with the
bridge's default 9876, which other projects use. This mod reports under `sources.waterwildlife` in
`/state`. The endpoints are described in the Test Bridge README.
