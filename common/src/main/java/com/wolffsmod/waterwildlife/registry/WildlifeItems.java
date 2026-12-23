package com.wolffsmod.waterwildlife.registry;

import com.wolffsmod.waterwildlife.biology.Species;
import com.wolffsmod.waterwildlife.platform.ItemRegistry;

import net.minecraft.world.item.Item;

import java.util.List;
import java.util.function.Supplier;

public final class WildlifeItems
{
    public static final Supplier<Item> EUROPEAN_PERCH_SPAWN_EGG = ItemRegistry.spawnEgg("european_perch_spawn_egg", WildlifeEntities.EUROPEAN_PERCH, Species.EUROPEAN_PERCH.scientificName(), 0x7D8440,
        0xDE5A2A);

    public static final Supplier<Item> SADDLED_SEABREAM_SPAWN_EGG = ItemRegistry.spawnEgg("saddled_seabream_spawn_egg", WildlifeEntities.SADDLED_SEABREAM, Species.SADDLED_SEABREAM.scientificName(),
        0xAEB9C4, 0x16181C);

    public static final Supplier<Item> TWO_BANDED_SEABREAM_SPAWN_EGG = ItemRegistry.spawnEgg("two_banded_seabream_spawn_egg", WildlifeEntities.TWO_BANDED_SEABREAM,
        Species.TWO_BANDED_SEABREAM.scientificName(), 0xB9B08A, 0x1B1A20);

    public static final Supplier<Item> NORTHERN_PIKE_SPAWN_EGG = ItemRegistry.spawnEgg("northern_pike_spawn_egg", WildlifeEntities.NORTHERN_PIKE, Species.NORTHERN_PIKE.scientificName(), 0x565F2E,
        0xE2D690);

    public static final Supplier<Item> COMMON_ROACH_SPAWN_EGG = ItemRegistry.spawnEgg("common_roach_spawn_egg", WildlifeEntities.COMMON_ROACH, Species.COMMON_ROACH.scientificName(), 0xB4BDBE,
        0xC8442A);

    private WildlifeItems()
    {}

    /** Loads this class, which queues the registrations above. */
    public static void initialize()
    {}

    public static List<Supplier<Item>> spawnEggs()
    {
        return List.of(EUROPEAN_PERCH_SPAWN_EGG, SADDLED_SEABREAM_SPAWN_EGG, TWO_BANDED_SEABREAM_SPAWN_EGG, NORTHERN_PIKE_SPAWN_EGG, COMMON_ROACH_SPAWN_EGG);
    }
}
