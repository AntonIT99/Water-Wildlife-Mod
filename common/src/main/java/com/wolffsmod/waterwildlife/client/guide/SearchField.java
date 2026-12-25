package com.wolffsmod.waterwildlife.client.guide;

import net.minecraft.client.gui.Font;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.components.EditBox;
import net.minecraft.network.chat.Component;

import java.util.function.Consumer;

/** Where the reader types a name. Light on dark, because the game draws typed text with a shadow, which would blur ink on paper. */
final class SearchField extends EditBox
{
    static final int HEIGHT = 13;
    private static final int PADDING = 3;
    private static final int LONGEST = 40;
    private static final int GROUND = 0xFF5B4630;
    private static final int GROUND_IN_USE = 0xFF000000 | Print.INK;
    private static final int LETTERS = 0xF3E6C8;
    private static final int HINT = 0xCDB98F;

    SearchField(Font font, Consumer<String> typed)
    {
        super(font, 0, 0, GuideScreen.PRINT_WIDTH - 2 * PADDING, HEIGHT - PADDING, Component.translatable("guide.waterwildlife.search"));
        setBordered(false);
        setMaxLength(LONGEST);
        setTextColor(LETTERS);
        setHint(getMessage().copy().withStyle(style -> style.withColor(HINT)));
        setResponder(typed);
    }

    void moveTo(int x, int y)
    {
        setX(x + PADDING);
        setY(y + PADDING);
    }

    /** So that the next letter begins a new search. */
    void selectAll()
    {
        setCursorPosition(getValue().length());
        setHighlightPos(0);
    }

    @Override
    public void renderWidget(GuiGraphics graphics, int mouseX, int mouseY, float partialTick)
    {
        graphics.fill(getX() - PADDING, getY() - PADDING, getX() + getWidth() + PADDING, getY() - PADDING + HEIGHT, isFocused() ? GROUND_IN_USE : GROUND);
        super.renderWidget(graphics, mouseX, mouseY, partialTick);
    }
}
