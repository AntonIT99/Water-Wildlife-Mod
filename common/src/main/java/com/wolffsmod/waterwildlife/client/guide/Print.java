package com.wolffsmod.waterwildlife.client.guide;

import net.minecraft.client.gui.Font;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.network.chat.Component;
import net.minecraft.util.FormattedCharSequence;

/** Writes a page from top to bottom, in ink rather than in the colours of a menu. */
final class Print
{
    static final int INK = 0x3B2A1A;
    static final int FADED_INK = 0x8C7657;
    private static final int HEADING_INK = 0x2F5D62;
    private static final int LINE = 9;
    /** Below it are the arrows that turn the page. */
    private static final int PRINT_HEIGHT = 147;
    private static final int INDENT = 4;

    final GuiGraphics graphics;
    final int x;
    private final Font font;
    private final int top;
    private int y;

    Print(GuiGraphics graphics, Font font, int x, int y)
    {
        this.graphics = graphics;
        this.font = font;
        this.x = x;
        this.top = y;
        this.y = y;
    }

    int y()
    {
        return this.y;
    }

    void space(int pixels)
    {
        this.y += pixels;
    }

    /** Leaves room for this many lines at the end of the page. */
    void toFoot(int lines)
    {
        this.y = this.top + PRINT_HEIGHT - lines * LINE;
    }

    void heading(Component text)
    {
        write(text, HEADING_INK, 0);
    }

    void text(Component text)
    {
        write(text, INK, 0);
    }

    void faded(Component text)
    {
        write(text, FADED_INK, 0);
    }

    /** Below a heading. */
    void fact(Component text)
    {
        write(text, INK, INDENT);
    }

    private void write(Component text, int ink, int indent)
    {
        for (FormattedCharSequence line : this.font.split(text, GuideScreen.PRINT_WIDTH - indent))
        {
            this.graphics.drawString(this.font, line, this.x + indent, this.y, ink, false);
            this.y += LINE;
        }
    }
}
