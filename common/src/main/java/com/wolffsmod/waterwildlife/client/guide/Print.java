package com.wolffsmod.waterwildlife.client.guide;

import net.minecraft.client.gui.Font;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.network.chat.Component;
import net.minecraft.util.FormattedCharSequence;

import java.util.ArrayList;
import java.util.List;
import java.util.function.Consumer;

/** Writes a page from top to bottom, in ink rather than in the colours of a menu. */
final class Print
{
    static final int INK = 0x3B2A1A;
    static final int FADED_INK = 0x8C7657;
    static final int HEADING_INK = 0x2F5D62;
    private static final int LINE = 9;
    /** Below it are the arrows that turn the page. */
    private static final int PRINT_HEIGHT = 175;
    private static final int INDENT = 4;
    private static final float SMALLEST = 0.75F;

    final GuiGraphics graphics;
    final int x;
    private final Font font;
    private final int top;
    /** Of the letters below the headings. A page with much on it is printed smaller. */
    private final float scale;
    /** Whether it only measures how long the page gets. */
    private final boolean isTrial;
    private float y;

    Print(GuiGraphics graphics, Font font, int x, int y)
    {
        this(graphics, font, x, y, 1.0F, false);
    }

    private Print(GuiGraphics graphics, Font font, int x, int y, float scale, boolean isTrial)
    {
        this.graphics = graphics;
        this.font = font;
        this.x = x;
        this.top = y;
        this.scale = scale;
        this.isTrial = isTrial;
        this.y = y;
    }

    /** Prints the page in the largest letters with which it ends above this height. */
    void fit(int end, Consumer<Print> content)
    {
        content.accept(new Print(this.graphics, this.font, this.x, this.top, scaleFor(end, content), false));
    }

    private float scaleFor(int end, Consumer<Print> content)
    {
        float scale = 1.0F;
        while (scale > SMALLEST && !fits(scale, end, content))
            scale -= 0.05F;
        return scale;
    }

    private boolean fits(float scale, int end, Consumer<Print> content)
    {
        Print trial = new Print(this.graphics, this.font, this.x, this.top, scale, true);
        content.accept(trial);
        return trial.y <= end;
    }

    int y()
    {
        return Math.round(this.y);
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
        this.graphics.drawString(this.font, end, this.x + GuideScreen.PRINT_WIDTH - this.font.width(end), y(), FADED_INK, false);
        heading(text);
    }

    void heading(Component text)
    {
        write(this.font.split(text, GuideScreen.PRINT_WIDTH), HEADING_INK, 0, 1.0F);
    }

    /** A heading that is a name. */
    void name(Component name)
    {
        write(splitName(this.font, name, GuideScreen.PRINT_WIDTH), HEADING_INK, 0, 1.0F);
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
        write(this.font.split(text, (int) ((GuideScreen.PRINT_WIDTH - indent) / this.scale)), ink, indent, this.scale);
    }

    private void write(List<FormattedCharSequence> lines, int ink, int indent, float scale)
    {
        for (FormattedCharSequence line : lines)
        {
            if (!this.isTrial)
            {
                this.graphics.pose().pushPose();
                this.graphics.pose().translate(this.x + indent, this.y, 0.0F);
                this.graphics.pose().scale(scale, scale, 1.0F);
                this.graphics.drawString(this.font, line, 0, 0, ink, false);
                this.graphics.pose().popPose();
            }
            this.y += LINE * scale;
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
