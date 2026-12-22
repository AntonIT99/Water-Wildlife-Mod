package com.wolffsmod.waterwildlife.world;

import com.wolffsmod.waterwildlife.platform.WildlifeConfig;

import net.minecraft.world.entity.EntityType;

import java.util.Set;

/** The vanilla fish a player may choose to replace with this mod's species. */
public final class VanillaFish
{
    private static final Set<EntityType<?>> TYPES = Set.of(EntityType.COD, EntityType.SALMON, EntityType.TROPICAL_FISH, EntityType.PUFFERFISH);

    private VanillaFish()
    {}

    public static Set<EntityType<?>> types()
    {
        return TYPES;
    }

    /**
     * Whether natural spawning should leave this type out. Only natural spawning asks: spawn eggs,
     * buckets, spawners and commands are deliberate, and fish already in the world stay.
     */
    public static boolean isSpawnDisabled(EntityType<?> type)
    {
        return WildlifeConfig.disableVanillaFish() && TYPES.contains(type);
    }
}
