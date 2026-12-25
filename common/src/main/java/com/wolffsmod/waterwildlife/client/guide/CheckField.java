package com.wolffsmod.waterwildlife.client.guide;

import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.Font;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.components.Button;
import net.minecraft.network.chat.CommonComponents;
import net.minecraft.network.chat.Component;
import net.minecraft.network.chat.MutableComponent;

/** A small box to tick. Vanilla's own is made differently in each version, and too large to stand in a row of three. */
final class CheckField extends Button
{
    static final int HEIGHT = 12;
    private static final int BOX = 9;
    private static final int GAP = 4;
    private static final int COLOUR = 0xFFFFFFFF;
    private static final int POINTED = 0xFFFFFFA0;

    private boolean checked;

    CheckField(int x, int y, Component text, boolean checked, Changed changed)
    {
        super(x, y, BOX + GAP + Minecraft.getInstance().font.width(text), HEIGHT, text, button -> changed.to(((CheckField) button).toggle()), DEFAULT_NARRATION);
        this.checked = checked;
    }

    @FunctionalInterface
    interface Changed
    {
        void to(boolean checked);
    }

    private boolean toggle()
    {
        this.checked = !this.checked;
        return this.checked;
    }

    @Override
    protected MutableComponent createNarrationMessage()
    {
        return CommonComponents.optionStatus(getMessage(), this.checked);
    }

    @Override
    protected void renderWidget(GuiGraphics graphics, int mouseX, int mouseY, float partialTick)
    {
        int colour = isHoveredOrFocused() ? POINTED : COLOUR;
        Font font = Minecraft.getInstance().font;
        int left = getX();
        int top = getY() + (HEIGHT - BOX) / 2;
        graphics.renderOutline(left, top, BOX, BOX, colour);
        if (this.checked)
            graphics.fill(left + 2, top + 2, left + BOX - 2, top + BOX - 2, colour);
        graphics.drawString(font, getMessage(), left + BOX + GAP, top + 1, colour);
    }
}
