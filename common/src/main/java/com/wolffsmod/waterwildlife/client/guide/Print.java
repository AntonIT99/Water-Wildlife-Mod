package com.wolffsmod.waterwildlife.client.guide;

import net.minecraft.client.gui.Font;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.network.chat.Component;
import net.minecraft.util.FormattedCharSequence;

import java.util.ArrayList;
import java.util.List;

/** Writes a page from top to bottom, in ink rather than in the colours of a menu. */
final class Print
{
    static final int INK = 0x3B2A1A;
    static final int FADED_INK = 0x8C7657;
    private static final int HEADING_INK = 0x2F5D62;
    private static final int LINE = 9;
    /** Below it are the arrows that turn the page. */
    private static final int PRINT_HEIGHT = 175;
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

    /** Where the page ends. */
    int foot()
    {
        return this.top + PRINT_HEIGHT;
    }

    /** Leaves room for this many lines at the end of the page. */
    void toFoot(int lines)
    {
        this.y = foot() - lines * LINE;
    }

    /** How many lines a fact takes. */
    int lines(Component fact)
    {
        return this.font.split(fact, GuideScreen.PRINT_WIDTH - INDENT).size();
    }

    /** A heading with something short at the other end of its line. */
    void heading(Component text, String end)
    {
        this.graphics.drawString(this.font, end, this.x + GuideScreen.PRINT_WIDTH - this.font.width(end), this.y, FADED_INK, false);
        heading(text);
    }

    void heading(Component text)
    {
        write(text, HEADING_INK, 0);
    }

    /** A heading that is a name. */
    void name(Component name)
    {
        write(splitName(this.font, name, GuideScreen.PRINT_WIDTH), HEADING_INK, 0);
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
        write(this.font.split(text, GuideScreen.PRINT_WIDTH - indent), ink, indent);
    }

    private void write(List<FormattedCharSequence> lines, int ink, int indent)
    {
        for (FormattedCharSequence line : lines)
        {
            this.graphics.drawString(this.font, line, this.x + indent, this.y, ink, false);
            this.y += LINE;
        }
    }

    /** The game breaks lines only at spaces, or else in the middle of a word, while many German names have a hyphen. */
    static List<FormattedCharSequence> splitName(Font font, Component name, int width)
    {
        List<FormattedCharSequence> lines = new ArrayList<>();
        String line = "";
        for (String part : name.getString().split("(?<=[ -])"))
        {
            if (!line.isEmpty() && font.width(styled(line + part, name)) > width)
            {
                lines.addAll(font.split(styled(line, name), width));
                line = "";
            }
            line += part;
        }
        lines.addAll(font.split(styled(line, name), width));
        return lines;
    }

    private static Component styled(String part, Component name)
    {
        return Component.literal(part.stripTrailing()).withStyle(name.getStyle());
    }
}
