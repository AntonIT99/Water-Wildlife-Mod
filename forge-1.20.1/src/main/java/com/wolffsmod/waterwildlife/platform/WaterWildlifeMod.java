package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.dev.GameTestSelection;
import com.wolffsmod.waterwildlife.guide.GuideCommand;
import com.wolffsmod.waterwildlife.registry.WildlifeBlocks;
import com.wolffsmod.waterwildlife.registry.WildlifeEntities;
import com.wolffsmod.waterwildlife.registry.WildlifeItems;
import com.wolffsmod.waterwildlife.registry.WildlifeTabs;
import com.wolffsmod.waterwildlife.world.EventCommand;
import com.wolffsmod.waterwildlife.world.RegionCommand;
import net.minecraftforge.api.distmarker.Dist;
import net.minecraftforge.common.MinecraftForge;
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
        WildlifeBlocks.initialize();
        WildlifeEntities.initialize();
        WildlifeItems.initialize();
        WildlifeTabs.initialize();
        BlockRegistry.attach(modBus);
        EntityRegistry.attach(modBus);
        ItemRegistry.attach(modBus);
        TabRegistry.attach(modBus);
        Recipes.attach(modBus);
        FishingLoot.attach(modBus);
        Network.initialize();
        modBus.addListener((EntityAttributeCreationEvent event) -> WildlifeEntities.registerAttributes(event::put));
        modBus.addListener(SpawnEvents::onRegisterPlacements);
        modBus.addListener((FMLCommonSetupEvent event) -> event.enqueueWork(WildlifeItems::registerDispenserBehaviour));
        modBus.addListener((RegisterGameTestsEvent event) -> GameTestSelection.register(event::register));
        MinecraftForge.EVENT_BUS.addListener(SpawnEvents::onPotentialSpawns);
        MinecraftForge.EVENT_BUS.addListener(SpawnEvents::onPositionCheck);
        MinecraftForge.EVENT_BUS.addListener(SpawnEvents::onLevelTick);
        MinecraftForge.EVENT_BUS.addListener(DivingEvents::onBreathe);
        MinecraftForge.EVENT_BUS.addListener((RegisterCommandsEvent event) -> GuideCommand.register(event.getDispatcher()));
        MinecraftForge.EVENT_BUS.addListener((RegisterCommandsEvent event) -> RegionCommand.register(event.getDispatcher()));
        MinecraftForge.EVENT_BUS.addListener((RegisterCommandsEvent event) -> EventCommand.register(event.getDispatcher()));

        // Forge 1.20.1's @Mod has no dist, so the client half is behind this check instead.
        if (FMLEnvironment.dist == Dist.CLIENT)
            WaterWildlifeClientSetup.attach(modBus);
    }
}
