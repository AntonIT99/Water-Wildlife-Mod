package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.client.aquarium.ClearView;
import net.neoforged.neoforge.client.event.RenderBlockScreenEffectEvent;
import net.neoforged.neoforge.client.event.ViewportEvent;

import net.minecraft.world.level.material.FogType;

/** The view from inside an aquarium, which vanilla would fill with the blue fog of deep water. */
final class UnderwaterView
{
    private UnderwaterView()
    {}

    static void onFog(ViewportEvent.RenderFog event)
    {
        if (event.getType() != FogType.WATER || !ClearView.isInAquarium(event.getCamera()))
            return;
        event.setNearPlaneDistance(ClearView.fogStart());
        event.setFarPlaneDistance(ClearView.fogEnd());
        // The distances only count if nobody else sets them afterwards.
        event.setCanceled(true);
    }

    static void onFogColour(ViewportEvent.ComputeFogColor event)
    {
        if (event.getCamera().getFluidInCamera() != FogType.WATER || !ClearView.isInAquarium(event.getCamera()))
            return;
        float[] colour = ClearView.fogColour((float) event.getPartialTick());
        event.setRed(colour[0]);
        event.setGreen(colour[1]);
        event.setBlue(colour[2]);
    }

    static void onOverlay(RenderBlockScreenEffectEvent event)
    {
        if (event.getOverlayType() == RenderBlockScreenEffectEvent.OverlayType.WATER && ClearView.isInAquarium())
            event.setCanceled(true);
    }
}
