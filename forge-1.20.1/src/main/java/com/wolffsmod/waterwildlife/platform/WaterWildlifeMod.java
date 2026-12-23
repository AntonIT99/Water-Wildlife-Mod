package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.dev.WildlifeGameTests;
import com.wolffsmod.waterwildlife.guide.GuideCommand;
import com.wolffsmod.waterwildlife.registry.WildlifeEntities;
import com.wolffsmod.waterwildlife.registry.WildlifeItems;
import com.wolffsmod.waterwildlife.world.RegionCommand;
import net.minecraftforge.api.distmarker.Dist;
import net.minecraftforge.common.MinecraftForge;
import net.minecraftforge.event.BuildCreativeModeTabContentsEvent;
import net.minecraftforge.event.RegisterCommandsEvent;
import net.minecraftforge.event.RegisterGameTestsEvent;
import net.minecraftforge.event.entity.EntityAttributeCreationEvent;
import net.minecraftforge.eventbus.api.IEventBus;
import net.minecraftforge.fml.common.Mod;
import net.minecraftforge.fml.config.ModConfig;
import net.minecraftforge.fml.event.lifecycle.FMLCommonSetupEvent;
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
        WildlifeItems.initialize();
        EntityRegistry.attach(modBus);
        ItemRegistry.attach(modBus);
        Recipes.attach(modBus);
        FishingLoot.attach(modBus);
        Network.initialize();
        modBus.addListener((EntityAttributeCreationEvent event) -> WildlifeEntities.registerAttributes(event::put));
        modBus.addListener(SpawnEvents::onRegisterPlacements);
        modBus.addListener(WaterWildlifeMod::addToCreativeTabs);
        modBus.addListener((FMLCommonSetupEvent event) -> event.enqueueWork(WildlifeItems::registerDispenserBehaviour));
        modBus.addListener((RegisterGameTestsEvent event) -> event.register(WildlifeGameTests.class));
        MinecraftForge.EVENT_BUS.addListener(SpawnEvents::onPotentialSpawns);
        MinecraftForge.EVENT_BUS.addListener(SpawnEvents::onLevelTick);
        MinecraftForge.EVENT_BUS.addListener((RegisterCommandsEvent event) -> GuideCommand.register(event.getDispatcher()));
        MinecraftForge.EVENT_BUS.addListener((RegisterCommandsEvent event) -> RegionCommand.register(event.getDispatcher()));

        // Forge 1.20.1's @Mod has no dist, so the client half is behind this check instead.
        if (FMLEnvironment.dist == Dist.CLIENT)
            WaterWildlifeClientSetup.attach(modBus);
    }

    private static void addToCreativeTabs(BuildCreativeModeTabContentsEvent event)
    {
        WildlifeItems.inTab(event.getTabKey()).forEach(event::accept);
    }
}
