package com.wolffsmod.waterwildlife.registry;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.platform.TabRegistry;

import net.minecraft.network.chat.Component;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.world.item.CreativeModeTab;
import net.minecraft.world.item.CreativeModeTabs;
import net.minecraft.world.item.ItemStack;

import java.util.List;
import java.util.function.Supplier;

/** The creative tabs of this mod. With so many species, vanilla's own tabs would be flooded. */
public final class WildlifeTabs
{
    private static final String SPAWN_EGGS = "spawn_eggs";
    private static final String BUCKETS = "buckets";
    private static final String CATCH = "catch";
    private static final String AQUARIUMS = "aquariums";

    static
    {
        add(SPAWN_EGGS, CreativeModeTabs.SPAWN_EGGS.location(), () -> new ItemStack(WildlifeItems.EUROPEAN_PERCH_SPAWN_EGG.get()), WildlifeItems::spawnEggStacks);
        add(BUCKETS, WaterWildlife.id(SPAWN_EGGS), () -> WildlifeItems.bucketStacks().get(0), WildlifeItems::bucketStacks);
        add(CATCH, WaterWildlife.id(BUCKETS), () -> new ItemStack(WildlifeItems.FIELD_GUIDE.get()), WildlifeItems::catchStacks);
        add(AQUARIUMS, WaterWildlife.id(CATCH), () -> new ItemStack(WildlifeItems.DARK_AQUARIUM.get()), WildlifeItems::aquariumStacks);
    }

    private WildlifeTabs()
    {}

    /** Loads this class, which queues the registrations above. */
    public static void initialize()
    {}

    private static void add(String name, ResourceLocation before, Supplier<ItemStack> icon, Supplier<List<ItemStack>> content)
    {
        TabRegistry.tab(name, () -> CreativeModeTab.builder().title(Component.translatable("itemGroup." + WaterWildlife.MOD_ID + "." + name)).icon(icon).withTabsBefore(before)
            .displayItems((parameters, output) -> output.acceptAll(content.get())).build());
    }
}
