package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.client.WildlifeClient;
import com.wolffsmod.waterwildlife.client.diving.DivingView;
import com.wolffsmod.waterwildlife.dev.BridgeHooks;

import net.neoforged.api.distmarker.Dist;
import net.neoforged.bus.api.IEventBus;
import net.neoforged.fml.ModList;
import net.neoforged.fml.common.Mod;
import net.neoforged.fml.event.lifecycle.FMLClientSetupEvent;
import net.neoforged.neoforge.client.event.ClientTickEvent;
import net.neoforged.neoforge.client.event.EntityRenderersEvent;
import net.neoforged.neoforge.client.event.RegisterMenuScreensEvent;
import net.neoforged.neoforge.common.NeoForge;

/** The client half. The dist on the annotation keeps a dedicated server from ever loading it. */
@Mod(value = WaterWildlife.MOD_ID, dist = Dist.CLIENT)
public final class WaterWildlifeClientMod
{
    public WaterWildlifeClientMod(IEventBus modBus)
    {
        WildlifeClient.initialize();
        modBus.addListener((EntityRenderersEvent.RegisterRenderers event) -> WildlifeClient.registerRenderers(event::registerEntityRenderer));
        modBus.addListener((EntityRenderersEvent.RegisterRenderers event) -> WildlifeClient.registerBlockRenderers(event::registerBlockEntityRenderer));
        modBus.addListener((RegisterMenuScreensEvent event) -> WildlifeClient.registerScreens(event::register));
        modBus.addListener(AquariumModel::onModifyBakingResult);
        modBus.addListener(DivingClient::onAddLayers);
        modBus.addListener(DivingClient::onRegisterGui);
        NeoForge.EVENT_BUS.addListener((ClientTickEvent.Post event) -> DivingView.tick());
        NeoForge.EVENT_BUS.addListener(UnderwaterView::onFog);
        NeoForge.EVENT_BUS.addListener(UnderwaterView::onFogColour);
        NeoForge.EVENT_BUS.addListener(UnderwaterView::onOverlay);
        modBus.addListener((FMLClientSetupEvent event) ->
        {
            event.enqueueWork(WildlifeClient::registerItemProperties);
            // The literal, not a constant of the bridge's: naming one would load a class that may be absent.
            if (ModList.get().isLoaded("testbridge"))
                BridgeHooks.register();
        });
    }
}
