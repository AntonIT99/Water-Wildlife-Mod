package com.wolffsmod.waterwildlife.client.guide;

import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.Tooltip;
import net.minecraft.network.chat.Component;

/** The picture of a species as a whole, with a magnifying glass in its corner: it leads to the animal itself. */
final class LookButton extends Button
{
    private static final int GLASS = 7;
    /** In front of the animal, which stands out of the page. */
    private static final float ABOVE_PICTURE = 250.0F;

    LookButton(int x, int y, int width, int height, OnPress look)
    {
        super(x, y, width, height, Component.translatable("guide.waterwildlife.viewer"), look, DEFAULT_NARRATION);
        setTooltip(Tooltip.create(getMessage()));
    }

    @Override
    protected void renderWidget(GuiGraphics graphics, int mouseX, int mouseY, float partialTick)
    {
        int ink = 0xFF000000 | (isHoveredOrFocused() ? Print.INK : Print.FADED_INK);
        int left = getX() + getWidth() - GLASS - 3;
        int top = getY() + getHeight() - GLASS - 3;
        graphics.pose().pushPose();
        graphics.pose().translate(0.0F, 0.0F, ABOVE_PICTURE);
        graphics.fill(left + 1, top, left + GLASS - 2, top + 1, ink);
        graphics.fill(left + 1, top + GLASS - 2, left + GLASS - 2, top + GLASS - 1, ink);
        graphics.fill(left, top + 1, left + 1, top + GLASS - 2, ink);
        graphics.fill(left + GLASS - 2, top + 1, left + GLASS - 1, top + GLASS - 2, ink);
        for (int i = 0; i < 3; i++)
            graphics.fill(left + GLASS - 2 + i, top + GLASS - 2 + i, left + GLASS + i, top + GLASS - 1 + i, ink);
        graphics.pose().popPose();
    }
}
