package com.wolffsmod.waterwildlife.world;

import net.minecraft.core.BlockPos;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.RandomSource;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.MobSpawnType;
import net.minecraft.world.level.ServerLevelAccessor;

/** The rule for spawner blocks. In nature the {@link WildlifeSpawner} chooses the place. */
public final class OpenWater
{
    private OpenWater()
    {}

    public static boolean canSpawn(EntityType<?> type, ServerLevelAccessor level, MobSpawnType reason, BlockPos pos, RandomSource random)
    {
        return level.getFluidState(pos).is(FluidTags.WATER);
    }
}
