package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.registry.WildlifeEntities;
import com.wolffsmod.waterwildlife.registry.WildlifeItems;
import net.neoforged.bus.api.IEventBus;
import net.neoforged.fml.ModContainer;
import net.neoforged.fml.common.Mod;
import net.neoforged.fml.config.ModConfig;
import net.neoforged.neoforge.common.NeoForge;
import net.neoforged.neoforge.event.BuildCreativeModeTabContentsEvent;
import net.neoforged.neoforge.event.entity.EntityAttributeCreationEvent;

import net.minecraft.world.item.CreativeModeTabs;

@Mod(WaterWildlife.MOD_ID)
public final class WaterWildlifeMod
{
    public WaterWildlifeMod(IEventBus modBus, ModContainer container)
    {
        container.registerConfig(ModConfig.Type.COMMON, WildlifeConfig.SPEC);
        WildlifeEntities.initialize();
        WildlifeItems.initialize();
        EntityRegistry.attach(modBus);
        ItemRegistry.attach(modBus);
        modBus.addListener((EntityAttributeCreationEvent event) -> WildlifeEntities.registerAttributes(event::put));
        modBus.addListener(SpawnEvents::onRegisterPlacements);
        modBus.addListener(WaterWildlifeMod::addToCreativeTabs);
        NeoForge.EVENT_BUS.addListener(SpawnEvents::onPotentialSpawns);
        NeoForge.EVENT_BUS.addListener(SpawnEvents::onLevelTick);
    }

    private static void addToCreativeTabs(BuildCreativeModeTabContentsEvent event)
    {
        if (event.getTabKey() == CreativeModeTabs.SPAWN_EGGS)
            WildlifeItems.spawnEggs().forEach(egg -> event.accept(egg.get()));
    }
}
