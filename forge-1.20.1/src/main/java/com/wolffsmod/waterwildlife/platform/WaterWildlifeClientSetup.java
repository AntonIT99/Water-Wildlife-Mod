package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.client.WildlifeClient;
import com.wolffsmod.waterwildlife.dev.BridgeHooks;

import net.minecraftforge.client.event.EntityRenderersEvent;
import net.minecraftforge.eventbus.api.IEventBus;
import net.minecraftforge.fml.ModList;
import net.minecraftforge.fml.event.lifecycle.FMLClientSetupEvent;

/** The client half. Only the client branch of the mod constructor may touch it. */
final class WaterWildlifeClientSetup
{
    private WaterWildlifeClientSetup()
    {}

    static void attach(IEventBus modBus)
    {
        WildlifeClient.initialize();
        modBus.addListener((EntityRenderersEvent.RegisterRenderers event) -> WildlifeClient.registerRenderers(event::registerEntityRenderer));
        modBus.addListener((FMLClientSetupEvent event) ->
        {
            event.enqueueWork(WildlifeClient::registerItemProperties);
            // The literal, not a constant of the bridge's: naming one would load a class that may be absent.
            if (ModList.get().isLoaded("testbridge"))
                BridgeHooks.register();
        });
    }
}
