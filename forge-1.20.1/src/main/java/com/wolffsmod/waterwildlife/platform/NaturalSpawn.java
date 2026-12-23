package com.wolffsmod.waterwildlife.platform;

import net.minecraftforge.event.ForgeEventFactory;
import org.jetbrains.annotations.Nullable;

import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.entity.MobSpawnType;
import net.minecraft.world.entity.SpawnGroupData;
import net.minecraft.world.entity.SpawnPlacements;

public final class NaturalSpawn
{
    private NaturalSpawn()
    {}

    /** Prepares a mob for its first appearance through the loader's event, so other mods can change or forbid it. */
    @Nullable
    public static SpawnGroupData prepare(Mob mob, ServerLevel level, @Nullable SpawnGroupData group)
    {
        return ForgeEventFactory.onFinalizeSpawn(mob, level, level.getCurrentDifficultyAt(mob.blockPosition()), MobSpawnType.NATURAL, group, null);
    }

    /** Whether this type looks for a place in the water. */
    public static boolean isInWater(EntityType<?> type)
    {
        return SpawnPlacements.getPlacementType(type) == SpawnPlacements.Type.IN_WATER;
    }
}
