package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.client.WildlifeClient;
import com.wolffsmod.waterwildlife.client.diving.DivingView;
import com.wolffsmod.waterwildlife.dev.BridgeHooks;
import net.minecraftforge.client.event.EntityRenderersEvent;
import net.minecraftforge.common.MinecraftForge;
import net.minecraftforge.event.TickEvent;
import net.minecraftforge.eventbus.api.IEventBus;
import net.minecraftforge.fml.ModList;
import net.minecraftforge.fml.event.lifecycle.FMLClientSetupEvent;

import net.minecraft.client.gui.screens.MenuScreens;

/** The client half. Only the client branch of the mod constructor may touch it. */
final class WaterWildlifeClientSetup
{
    private WaterWildlifeClientSetup()
    {}

    static void attach(IEventBus modBus)
    {
        WildlifeClient.initialize();
        modBus.addListener((EntityRenderersEvent.RegisterRenderers event) -> WildlifeClient.registerRenderers(event::registerEntityRenderer));
        modBus.addListener((EntityRenderersEvent.RegisterRenderers event) -> WildlifeClient.registerBlockRenderers(event::registerBlockEntityRenderer));
        modBus.addListener(AquariumModel::onModifyBakingResult);
        modBus.addListener(DivingClient::onAddLayers);
        modBus.addListener(DivingClient::onRegisterGui);
        MinecraftForge.EVENT_BUS.addListener((TickEvent.ClientTickEvent event) ->
        {
            if (event.phase == TickEvent.Phase.END)
                DivingView.tick();
        });
        MinecraftForge.EVENT_BUS.addListener(UnderwaterView::onFog);
        MinecraftForge.EVENT_BUS.addListener(UnderwaterView::onFogColour);
        MinecraftForge.EVENT_BUS.addListener(UnderwaterView::onOverlay);
        modBus.addListener((FMLClientSetupEvent event) ->
        {
            event.enqueueWork(WildlifeClient::registerItemProperties);
            event.enqueueWork(() -> WildlifeClient.registerScreens(MenuScreens::register));
            // The literal, not a constant of the bridge's: naming one would load a class that may be absent.
            if (ModList.get().isLoaded("testbridge"))
                BridgeHooks.register();
        });
    }
}
