package com.wolffsmod.waterwildlife.world;

import org.jetbrains.annotations.Nullable;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.Items;

import java.util.Arrays;
import java.util.Locale;

/** Every vanilla mob that lives in water and spawns naturally. Each has a config option of its own. */
public enum VanillaAquatic
{
    COD(EntityType.COD, Items.COD), SALMON(EntityType.SALMON, Items.SALMON), TROPICAL_FISH(EntityType.TROPICAL_FISH, Items.TROPICAL_FISH), PUFFERFISH(EntityType.PUFFERFISH, Items.PUFFERFISH), SQUID(
        EntityType.SQUID, null), GLOW_SQUID(EntityType.GLOW_SQUID,
            null), DOLPHIN(EntityType.DOLPHIN, null), AXOLOTL(EntityType.AXOLOTL, null), TURTLE(EntityType.TURTLE, null), DROWNED(EntityType.DROWNED, null), GUARDIAN(EntityType.GUARDIAN, null);

    private final EntityType<? extends Mob> type;
    /** What the rod catches of it, if anything. */
    @Nullable
    private final Item caught;

    VanillaAquatic(EntityType<? extends Mob> type, @Nullable Item caught)
    {
        this.type = type;
        this.caught = caught;
    }

    public EntityType<? extends Mob> type()
    {
        return this.type;
    }

    /** Its name in the config, which is also vanilla's. */
    public String id()
    {
        return name().toLowerCase(Locale.ROOT);
    }

    @Nullable
    public static VanillaAquatic of(EntityType<?> type)
    {
        return Arrays.stream(values()).filter(one -> one.type == type).findAny().orElse(null);
    }

    @Nullable
    public static VanillaAquatic caughtAs(Item item)
    {
        return Arrays.stream(values()).filter(one -> one.caught == item).findAny().orElse(null);
    }
}
