package com.wolffsmod.waterwildlife.world;

import net.minecraft.core.BlockPos;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.RandomSource;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.MobSpawnType;
import net.minecraft.world.level.ServerLevelAccessor;
import net.minecraft.world.level.levelgen.Heightmap;

/** Spawn rule for animals of rivers, lakes and the sea, as opposed to flooded caves. */
public final class OpenWater
{
    private OpenWater()
    {}

    public static boolean canSpawn(EntityType<?> type, ServerLevelAccessor level, MobSpawnType reason, BlockPos pos, RandomSource random)
    {
        if (!isWater(level, pos))
            return false;
        // Spawners and eggs are deliberate; only nature has to find a proper habitat.
        if (reason != MobSpawnType.NATURAL && reason != MobSpawnType.CHUNK_GENERATION)
            return true;
        boolean deepEnough = isWater(level, pos.below()) || isWater(level, pos.above());
        return deepEnough && pos.getY() >= level.getHeight(Heightmap.Types.OCEAN_FLOOR, pos.getX(), pos.getZ());
    }

    private static boolean isWater(ServerLevelAccessor level, BlockPos pos)
    {
        return level.getFluidState(pos).is(FluidTags.WATER);
    }
}
