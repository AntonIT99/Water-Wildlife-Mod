package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.client.diving.DivingGearLayer;
import com.wolffsmod.waterwildlife.client.diving.DivingView;
import net.neoforged.neoforge.client.event.EntityRenderersEvent;
import net.neoforged.neoforge.client.event.RegisterGuiLayersEvent;
import net.neoforged.neoforge.client.gui.VanillaGuiLayers;

import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.entity.ArmorStandRenderer;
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
            if (event.getSkin(skin) instanceof PlayerRenderer renderer)
                DivingGearLayer.addTo(renderer);
        });
        if (event.getRenderer(EntityType.ARMOR_STAND) instanceof ArmorStandRenderer renderer)
            DivingGearLayer.addTo(renderer);
    }

    static void onRegisterGui(RegisterGuiLayersEvent event)
    {
        event.registerAbove(VanillaGuiLayers.AIR_LEVEL, WaterWildlife.id("diving_gauge"),
            (graphics, delta) -> Minecraft.getInstance().gui.rightHeight += DivingView.drawGauge(graphics, Minecraft.getInstance().gui.rightHeight));
    }
}
