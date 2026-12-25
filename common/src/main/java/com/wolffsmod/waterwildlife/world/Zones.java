package com.wolffsmod.waterwildlife.world;

import com.wolffsmod.waterwildlife.ecology.Community;
import com.wolffsmod.waterwildlife.ecology.Landscape.Zone;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.Holder;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.tags.BiomeTags;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.biome.Biome;

import java.util.EnumMap;
import java.util.HashMap;
import java.util.Map;

/** Tells in which climate each cell of the world lies, and remembers it for a while. Never loads a chunk. */
final class Zones
{
    /** Biomes asked for along each side of a cell. */
    private static final int SAMPLES = 3;
    private static final int MAX_REMEMBERED = 8192;

    private final Map<Long, Ground> known = new HashMap<>();
    /** The biomes stay, but reloading data packs can change the tags the climate follows from. */
    private long expires;

    /** What most of a cell's land and most of its sea are like. Null where it has none. */
    private record Ground(@Nullable Zone land, @Nullable Zone sea)
    {}

    /**
     * The sea near a coast belongs to its land, or a river would often end in the sea of another continent: vanilla has cold seas beside
     * temperate plains. So two climates of the sea meet offshore.
     */
    @Nullable
    Zone at(ServerLevel level, int cellX, int cellZ)
    {
        long now = level.getGameTime();
        if (!WaterSurveyor.isValid(this.expires, now) || this.known.size() >= MAX_REMEMBERED)
        {
            this.known.clear();
            this.expires = now + WaterSurveyor.VALID_TICKS;
        }
        Ground here = ground(level, cellX, cellZ);
        if (here.land != null)
            return here.land;
        Map<Zone, Integer> coasts = new EnumMap<>(Zone.class);
        for (int x = cellX - 1; x <= cellX + 1; x++)
            for (int z = cellZ - 1; z <= cellZ + 1; z++)
                count(coasts, ground(level, x, z).land);
        return coasts.isEmpty() ? here.sea : most(coasts);
    }

    private Ground ground(ServerLevel level, int cellX, int cellZ)
    {
        long key = ChunkPos.asLong(cellX, cellZ);
        Ground ground = this.known.get(key);
        if (ground == null)
        {
            ground = look(level, cellX * Community.CELL_SIZE, cellZ * Community.CELL_SIZE);
            this.known.put(key, ground);
        }
        return ground;
    }

    private static Ground look(ServerLevel level, int fromX, int fromZ)
    {
        Map<Zone, Integer> land = new EnumMap<>(Zone.class);
        Map<Zone, Integer> sea = new EnumMap<>(Zone.class);
        for (int x = 0; x < SAMPLES; x++)
        {
            for (int z = 0; z < SAMPLES; z++)
            {
                Holder<Biome> biome = WaterSurveyor.biome(level, fromX + inside(x), fromZ + inside(z));
                if (WaterSurveyor.isSea(biome))
                    count(sea, Zone.ofSea(WaterSurveyor.seaTemperature(biome)));
                // Rivers and beaches have the same temperature in nearly every climate.
                else if (!biome.is(BiomeTags.IS_RIVER) && !biome.is(BiomeTags.IS_BEACH))
                    count(land, Zone.ofLand(WaterSurveyor.landTemperature(biome)));
            }
        }
        return new Ground(most(land), most(sea));
    }

    private static int inside(int sample)
    {
        return (2 * sample + 1) * Community.CELL_SIZE / (2 * SAMPLES);
    }

    private static void count(Map<Zone, Integer> zones, @Nullable Zone zone)
    {
        if (zone != null)
            zones.merge(zone, 1, Integer::sum);
    }

    @Nullable
    private static Zone most(Map<Zone, Integer> zones)
    {
        return zones.entrySet().stream().max(Map.Entry.comparingByValue()).map(Map.Entry::getKey).orElse(null);
    }
}
