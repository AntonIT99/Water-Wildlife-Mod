package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.registry.WildlifeEntities;

import net.minecraftforge.api.distmarker.Dist;
import net.minecraftforge.common.MinecraftForge;
import net.minecraftforge.event.entity.EntityAttributeCreationEvent;
import net.minecraftforge.eventbus.api.IEventBus;
import net.minecraftforge.fml.common.Mod;
import net.minecraftforge.fml.config.ModConfig;
import net.minecraftforge.fml.javafmlmod.FMLJavaModLoadingContext;
import net.minecraftforge.fml.loading.FMLEnvironment;

@Mod(WaterWildlife.MOD_ID)
public final class WaterWildlifeMod
{
    public WaterWildlifeMod(FMLJavaModLoadingContext context)
    {
        IEventBus modBus = context.getModEventBus();
        context.registerConfig(ModConfig.Type.COMMON, WildlifeConfig.SPEC);
        WildlifeEntities.initialize();
        EntityRegistry.attach(modBus);
        modBus.addListener((EntityAttributeCreationEvent event) -> WildlifeEntities.registerAttributes(event::put));
        MinecraftForge.EVENT_BUS.addListener(SpawnEvents::onPotentialSpawns);

        // Forge 1.20.1's @Mod has no dist, so the client half is behind this check instead.
        if (FMLEnvironment.dist == Dist.CLIENT)
            WaterWildlifeClientSetup.attach(modBus);
    }
}
