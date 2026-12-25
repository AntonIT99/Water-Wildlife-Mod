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
import net.neoforged.bus.api.IEventBus;
import net.neoforged.fml.ModContainer;
import net.neoforged.fml.common.Mod;
import net.neoforged.fml.config.ModConfig;
import net.neoforged.fml.event.lifecycle.FMLCommonSetupEvent;
import net.neoforged.neoforge.common.NeoForge;
import net.neoforged.neoforge.event.RegisterCommandsEvent;
import net.neoforged.neoforge.event.RegisterGameTestsEvent;
import net.neoforged.neoforge.event.entity.EntityAttributeCreationEvent;

@Mod(WaterWildlife.MOD_ID)
public final class WaterWildlifeMod
{
    public WaterWildlifeMod(IEventBus modBus, ModContainer container)
    {
        container.registerConfig(ModConfig.Type.COMMON, WildlifeConfig.SPEC);
        WildlifeBlocks.initialize();
        WildlifeEntities.initialize();
        WildlifeItems.initialize();
        WildlifeTabs.initialize();
        BlockRegistry.attach(modBus);
        EntityRegistry.attach(modBus);
        ItemRegistry.attach(modBus);
        TabRegistry.attach(modBus);
        StackData.attach(modBus);
        Recipes.attach(modBus);
        FishingLoot.attach(modBus);
        modBus.addListener(Network::onRegisterPayloads);
        modBus.addListener((EntityAttributeCreationEvent event) -> WildlifeEntities.registerAttributes(event::put));
        modBus.addListener(SpawnEvents::onRegisterPlacements);
        modBus.addListener((FMLCommonSetupEvent event) -> event.enqueueWork(WildlifeItems::registerDispenserBehaviour));
        modBus.addListener((RegisterGameTestsEvent event) -> GameTestSelection.register(event::register));
        NeoForge.EVENT_BUS.addListener(SpawnEvents::onPotentialSpawns);
        NeoForge.EVENT_BUS.addListener(SpawnEvents::onPositionCheck);
        NeoForge.EVENT_BUS.addListener(SpawnEvents::onLevelTick);
        NeoForge.EVENT_BUS.addListener(DivingEvents::onBreathe);
        NeoForge.EVENT_BUS.addListener((RegisterCommandsEvent event) -> GuideCommand.register(event.getDispatcher()));
        NeoForge.EVENT_BUS.addListener((RegisterCommandsEvent event) -> RegionCommand.register(event.getDispatcher()));
        NeoForge.EVENT_BUS.addListener((RegisterCommandsEvent event) -> EventCommand.register(event.getDispatcher()));
    }
}
