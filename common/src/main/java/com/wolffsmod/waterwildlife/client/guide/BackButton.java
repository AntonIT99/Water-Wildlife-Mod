package com.wolffsmod.waterwildlife.client.guide;

import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.Tooltip;
import net.minecraft.client.resources.sounds.SimpleSoundInstance;
import net.minecraft.client.sounds.SoundManager;
import net.minecraft.network.chat.CommonComponents;
import net.minecraft.sounds.SoundEvents;

/** An arrow in the upper corner of the book that leads to the pages that were open before. It fits into the margin above the print. */
final class BackButton extends Button
{
    private static final int WIDTH = 20;
    private static final int HEIGHT = 11;
    private static final int ARROW_LENGTH = 11;
    private static final int ARROW_HEAD = 4;

    BackButton(int x, int y, OnPress back)
    {
        super(x, y, WIDTH, HEIGHT, CommonComponents.GUI_BACK, back, DEFAULT_NARRATION);
        setTooltip(Tooltip.create(getMessage()));
    }

    @Override
    protected void renderWidget(GuiGraphics graphics, int mouseX, int mouseY, float partialTick)
    {
        int ink = 0xFF000000 | (isHoveredOrFocused() ? Print.INK : Print.HEADING_INK);
        int left = getX() + 2;
        int middle = getY() + HEIGHT / 2 + 1;
        for (int i = 0; i < ARROW_HEAD; i++)
            graphics.fill(left + i, middle - i, left + i + 1, middle + i + 1, ink);
        graphics.fill(left + ARROW_HEAD, middle, left + ARROW_LENGTH, middle + 1, ink);
    }

    @Override
    public void playDownSound(SoundManager sounds)
    {
        sounds.play(SimpleSoundInstance.forUI(SoundEvents.BOOK_PAGE_TURN, 1.0F));
    }
}
