package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.client.diving.DivingGearLayer;
import com.wolffsmod.waterwildlife.client.diving.DivingView;
import net.minecraftforge.client.event.EntityRenderersEvent;
import net.minecraftforge.client.event.RegisterGuiOverlaysEvent;
import net.minecraftforge.client.gui.overlay.VanillaGuiOverlay;

import net.minecraft.client.renderer.entity.ArmorStandRenderer;
import net.minecraft.client.renderer.entity.EntityRenderer;
import net.minecraft.client.renderer.entity.player.PlayerRenderer;
import net.minecraft.world.entity.EntityType;

/** Where the drawing of the diving gear is hooked in. */
final class DivingClient
{
    private DivingClient()
    {}

    static void onAddLayers(EntityRenderersEvent.AddLayers event)
    {
        event.getSkins().forEach(skin ->
        {
            EntityRenderer<?> renderer = event.getPlayerSkin(skin);
            if (renderer instanceof PlayerRenderer player)
                DivingGearLayer.addTo(player);
        });
        EntityRenderer<?> renderer = event.getEntityRenderer(EntityType.ARMOR_STAND);
        if (renderer instanceof ArmorStandRenderer stand)
            DivingGearLayer.addTo(stand);
    }

    static void onRegisterGui(RegisterGuiOverlaysEvent event)
    {
        event.registerAbove(VanillaGuiOverlay.AIR_LEVEL.id(), "diving_gauge", (gui, graphics, partialTick, width, height) -> gui.rightHeight += DivingView.drawGauge(graphics, gui.rightHeight));
    }
}
