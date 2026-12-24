package com.wolffsmod.waterwildlife.world;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.ecology.WaterBody;
import com.wolffsmod.waterwildlife.platform.LevelMemory;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.ChunkPos;

import java.util.HashMap;
import java.util.Map;
import java.util.Set;

/**
 * From which cell each lake takes its species, saved with the world. A lake comes into view piece by piece, and what lives in it must not depend
 * on how much of it is loaded: so the piece that somebody saw first decides for the rest.
 */
final class Lakes extends LevelMemory
{
    private static final String NAME = WaterWildlife.MOD_ID + "_lakes";
    /** In cells. The ends of a lake larger than this differ, as those of a real one do, and else a chain of lakes could cross half the world. */
    private static final int FARTHEST = 3;

    /** By region. Only lakes that reach into several regions need it. */
    private final Map<Long, Long> cells = new HashMap<>();

    static Lakes of(ServerLevel level)
    {
        return LevelMemory.of(level, NAME, Lakes::new, Lakes::load);
    }

    /**
     * @param lake
     *            all regions the lake is known to reach, nearest first, with this one
     */
    long cellOf(WaterBody.Region region, Set<WaterBody.Region> lake)
    {
        long own = ChunkPos.asLong(region.cellX(), region.cellZ());
        if (lake.size() < 2)
            return this.cells.getOrDefault(key(region), own);
        Long known = this.cells.get(key(region));
        if (known != null)
            return known;
        long cell = lake.stream().map(other -> this.cells.get(key(other))).filter(other -> other != null && isNear(region, other)).findFirst().orElse(own);
        this.cells.put(key(region), cell);
        setDirty();
        return cell;
    }

    private static boolean isNear(WaterBody.Region region, long cell)
    {
        return Math.max(Math.abs(ChunkPos.getX(cell) - region.cellX()), Math.abs(ChunkPos.getZ(cell) - region.cellZ())) <= FARTHEST;
    }

    private static long key(WaterBody.Region region)
    {
        return ChunkPos.asLong(region.x(), region.z());
    }

    // ---- saving

    @Override
    public void write(CompoundTag tag)
    {
        long[] pairs = new long[this.cells.size() * 2];
        int i = 0;
        for (Map.Entry<Long, Long> entry : this.cells.entrySet())
        {
            pairs[i++] = entry.getKey();
            pairs[i++] = entry.getValue();
        }
        tag.putLongArray("cells", pairs);
    }

    private static Lakes load(CompoundTag tag)
    {
        Lakes loaded = new Lakes();
        long[] pairs = tag.getLongArray("cells");
        for (int i = 0; i + 1 < pairs.length; i += 2)
            loaded.cells.put(pairs[i], pairs[i + 1]);
        return loaded;
    }
}
