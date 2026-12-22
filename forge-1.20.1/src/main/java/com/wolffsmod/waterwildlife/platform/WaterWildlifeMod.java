package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.registry.WildlifeEntities;
import com.wolffsmod.waterwildlife.registry.WildlifeItems;
import net.minecraftforge.api.distmarker.Dist;
import net.minecraftforge.common.MinecraftForge;
import net.minecraftforge.event.BuildCreativeModeTabContentsEvent;
import net.minecraftforge.event.entity.EntityAttributeCreationEvent;
import net.minecraftforge.eventbus.api.IEventBus;
import net.minecraftforge.fml.common.Mod;
import net.minecraftforge.fml.config.ModConfig;
import net.minecraftforge.fml.javafmlmod.FMLJavaModLoadingContext;
import net.minecraftforge.fml.loading.FMLEnvironment;

import net.minecraft.world.item.CreativeModeTabs;

@Mod(WaterWildlife.MOD_ID)
public final class WaterWildlifeMod
{
    public WaterWildlifeMod(FMLJavaModLoadingContext context)
    {
        IEventBus modBus = context.getModEventBus();
        context.registerConfig(ModConfig.Type.COMMON, WildlifeConfig.SPEC);
        WildlifeEntities.initialize();
        WildlifeItems.initialize();
        EntityRegistry.attach(modBus);
        ItemRegistry.attach(modBus);
        modBus.addListener((EntityAttributeCreationEvent event) -> WildlifeEntities.registerAttributes(event::put));
        modBus.addListener(SpawnEvents::onRegisterPlacements);
        modBus.addListener(WaterWildlifeMod::addToCreativeTabs);
        MinecraftForge.EVENT_BUS.addListener(SpawnEvents::onPotentialSpawns);
        MinecraftForge.EVENT_BUS.addListener(SpawnEvents::onLevelTick);

        // Forge 1.20.1's @Mod has no dist, so the client half is behind this check instead.
        if (FMLEnvironment.dist == Dist.CLIENT)
            WaterWildlifeClientSetup.attach(modBus);
    }

    private static void addToCreativeTabs(BuildCreativeModeTabContentsEvent event)
    {
        if (event.getTabKey() == CreativeModeTabs.SPAWN_EGGS)
            WildlifeItems.spawnEggs().forEach(egg -> event.accept(egg.get()));
    }
}
