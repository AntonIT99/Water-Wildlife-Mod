package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.registry.WildlifeEntities;

import net.neoforged.bus.api.IEventBus;
import net.neoforged.fml.ModContainer;
import net.neoforged.fml.common.Mod;
import net.neoforged.fml.config.ModConfig;
import net.neoforged.neoforge.common.NeoForge;
import net.neoforged.neoforge.event.entity.EntityAttributeCreationEvent;

@Mod(WaterWildlife.MOD_ID)
public final class WaterWildlifeMod
{
    public WaterWildlifeMod(IEventBus modBus, ModContainer container)
    {
        container.registerConfig(ModConfig.Type.COMMON, WildlifeConfig.SPEC);
        WildlifeEntities.initialize();
        EntityRegistry.attach(modBus);
        modBus.addListener((EntityAttributeCreationEvent event) -> WildlifeEntities.registerAttributes(event::put));
        NeoForge.EVENT_BUS.addListener(SpawnEvents::onPotentialSpawns);
    }
}
