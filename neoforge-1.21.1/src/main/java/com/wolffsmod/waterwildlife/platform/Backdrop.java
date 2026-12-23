package com.wolffsmod.waterwildlife.platform;

import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.screens.Screen;

/** What vanilla draws between the world and a screen: the later version blurs the world, the earlier one darkens it. */
public final class Backdrop
{
    private Backdrop()
    {}

    public static void draw(Screen screen, GuiGraphics graphics, int mouseX, int mouseY, float partialTick)
    {
        screen.renderBackground(graphics, mouseX, mouseY, partialTick);
    }
}
