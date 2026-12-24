package com.wolffsmod.waterwildlife.client.diving;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.diving.DivingMaskItem;
import com.wolffsmod.waterwildlife.diving.DivingRules;
import com.wolffsmod.waterwildlife.diving.DivingTankItem;
import com.wolffsmod.waterwildlife.diving.HandPumpItem;

import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.util.Mth;
import net.minecraft.world.item.ItemStack;

/** What divers themselves see of their gear. */
public final class DivingView
{
    /** As the game counts it: eyes that have been under water for 30 seconds. */
    private static final int USED_TO_WATER = 600;

    private static final ResourceLocation GAUGE = WaterWildlife.id("textures/gui/diving_gauge.png");
    /** One picture for each position of the needle, in rows. */
    private static final int GAUGE_SIZE = 18;
    private static final int POSITIONS = 25;
    private static final int POSITIONS_PER_ROW = 5;
    private static final int GAUGE_SHEET = 128;
    /** From the middle of the screen to where the hearts and the air bubbles end. */
    private static final int HALF_HOTBAR = 91;

    private DivingView()
    {}

    /** Called every tick. A mask gives at once the sight for which bare eyes need half a minute. */
    public static void tick()
    {
        LocalPlayer player = Minecraft.getInstance().player;
        if (player != null && DivingMaskItem.helps(player))
            player.waterVisionTime = USED_TO_WATER;
    }

    /**
     * Draws how full the tank is, right above the air bubbles.
     *
     * @param bottom
     *            how many pixels at the bottom of the screen are taken
     * @return how many more are taken now
     */
    public static int drawGauge(GuiGraphics graphics, int bottom)
    {
        Minecraft minecraft = Minecraft.getInstance();
        LocalPlayer player = minecraft.player;
        if (player == null || minecraft.options.hideGui || minecraft.gameMode == null || !minecraft.gameMode.canHurtPlayer())
            return 0;
        ItemStack tank = DivingTankItem.wornBy(player);
        // On land only while it is being filled.
        if (tank.isEmpty() || !player.isInWater() && !(player.isUsingItem() && player.getUseItem().getItem() instanceof HandPumpItem))
            return 0;
        // Rounded up, so that only an empty tank shows nothing.
        int position = Mth.positiveCeilDiv((POSITIONS - 1) * DivingTankItem.air(tank), DivingRules.FULL);
        int x = graphics.guiWidth() / 2 + HALF_HOTBAR - GAUGE_SIZE;
        int y = graphics.guiHeight() - bottom - GAUGE_SIZE + 9;
        graphics.blit(GAUGE, x, y, position % POSITIONS_PER_ROW * GAUGE_SIZE, position / POSITIONS_PER_ROW * GAUGE_SIZE, GAUGE_SIZE, GAUGE_SIZE, GAUGE_SHEET, GAUGE_SHEET);
        return GAUGE_SIZE + 1;
    }
}
