package com.wolffsmod.waterwildlife.client.guide;

import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.Font;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.Tooltip;
import net.minecraft.network.chat.Component;

/** Beside the arrow at the foot of a list: a funnel and the name of the filter. Each click goes on to the next. */
final class FilterButton extends Button
{
    static final int WIDTH = 112;
    private static final int HEIGHT = 12;
    private static final int FUNNEL = 7;

    FilterButton(int x, int y, SpeciesFilter filter, OnPress next)
    {
        super(x, y, WIDTH, HEIGHT, Component.translatable("guide.waterwildlife.filter." + filter.id()), next, DEFAULT_NARRATION);
        setTooltip(Tooltip.create(Component.translatable("guide.waterwildlife.filter")));
    }

    @Override
    protected void renderWidget(GuiGraphics graphics, int mouseX, int mouseY, float partialTick)
    {
        int ink = isHoveredOrFocused() ? Print.INK : Print.HEADING_INK;
        Font font = Minecraft.getInstance().font;
        int left = getX() + (getWidth() - FUNNEL - 3 - font.width(getMessage())) / 2;
        int top = getY() + 2;
        for (int i = 0; i < 4; i++)
            graphics.fill(left + i, top + i, left + FUNNEL - i, top + i + 1, 0xFF000000 | ink);
        graphics.fill(left + 3, top + 4, left + 4, top + 7, 0xFF000000 | ink);
        graphics.drawString(font, getMessage(), left + FUNNEL + 3, top, ink, false);
    }
}
