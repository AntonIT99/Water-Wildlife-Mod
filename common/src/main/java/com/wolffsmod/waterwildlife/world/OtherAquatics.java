package com.wolffsmod.waterwildlife.world;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.platform.NaturalSpawn;
import com.wolffsmod.waterwildlife.platform.WildlifeConfig;

import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.MobSpawnType;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.Level;

/** The aquatic mobs of vanilla and of other mods, which a player may choose to replace with this mod's species. */
public final class OtherAquatics
{
    private OtherAquatics()
    {}

    /**
     * Whether natural spawning should leave this type out. Only natural spawning asks: spawn eggs,
     * buckets, spawners and commands are deliberate, and mobs already in the world stay.
     */
    public static boolean isSpawnDisabled(EntityType<?> type, Level level)
    {
        VanillaAquatic vanilla = VanillaAquatic.of(type);
        return vanilla != null && WildlifeConfig.disablesVanilla(vanilla) || areAllDisabled(level) && isOther(type);
    }

    /** For the mobs that come with new land, such as turtles, which are not drawn from the list of potential spawns. */
    public static boolean isSpawnDisabled(EntityType<?> type, Level level, MobSpawnType reason)
    {
        return (reason == MobSpawnType.NATURAL || reason == MobSpawnType.CHUNK_GENERATION) && isSpawnDisabled(type, level);
    }

    /** Whether the rod should no longer catch this fish where species of this mod live. */
    public static boolean isCatchDisabled(ItemStack fish, Level level)
    {
        VanillaAquatic vanilla = VanillaAquatic.caughtAs(fish.getItem());
        return vanilla != null && WildlifeConfig.disablesVanilla(vanilla) || areAllDisabled(level);
    }

    private static boolean areAllDisabled(Level level)
    {
        return level.dimension() == Level.OVERWORLD && WildlifeConfig.disableAllOtherAquaticSpawns();
    }

    /** Aquatic, but not of this mod. Other mods do not all use vanilla's categories for water, so where a mob spawns counts too. */
    public static boolean isOther(EntityType<?> type)
    {
        if (BuiltInRegistries.ENTITY_TYPE.getKey(type).getNamespace().equals(WaterWildlife.MOD_ID))
            return false;
        return switch (type.getCategory())
        {
            case WATER_AMBIENT, WATER_CREATURE, UNDERGROUND_WATER_CREATURE, AXOLOTLS -> true;
            // The turtle spawns on the beach.
            default -> VanillaAquatic.of(type) != null || NaturalSpawn.isInWater(type);
        };
    }
}
