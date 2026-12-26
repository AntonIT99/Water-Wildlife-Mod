package com.wolffsmod.waterwildlife.client.guide;

import com.wolffsmod.waterwildlife.ecology.Realm;
import org.jetbrains.annotations.Nullable;

import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.Font;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.Tooltip;
import net.minecraft.client.resources.sounds.SimpleSoundInstance;
import net.minecraft.client.sounds.SoundManager;
import net.minecraft.network.chat.Component;
import net.minecraft.sounds.SoundEvents;

/** A line in the table of contents that leads to the chapter of a realm. */
final class RegionRow extends Button
{
    static final int HEIGHT = 10;
    private static final int MARGIN = 4;
    /** Narrower, for a long name and a two-digit count just fit into one line. */
    private static final int RIGHT_MARGIN = 1;
    private static final int UNDER_POINTER = 0x30704A1E;
    private static final int DOTS = 4;
    private static final int PIN = 0xFFA8432F;

    private final Realm realm;
    private final String count;
    private final boolean here;

    /** With what is said about the waters around the reader, if they belong to it. */
    RegionRow(int x, int y, Realm realm, String count, @Nullable Component here, OnPress open)
    {
        super(x, y, GuideScreen.PRINT_WIDTH, HEIGHT, RangeMap.title(realm), open, DEFAULT_NARRATION);
        this.realm = realm;
        this.count = count;
        this.here = here != null;
        if (here != null)
            setTooltip(Tooltip.create(here));
    }

    Realm realm()
    {
        return this.realm;
    }

    @Override
    protected void renderWidget(GuiGraphics graphics, int mouseX, int mouseY, float partialTick)
    {
        if (isHoveredOrFocused())
            graphics.fill(getX(), getY(), getX() + getWidth(), getY() + getHeight(), UNDER_POINTER);
        Font font = Minecraft.getInstance().font;
        int y = getY() + (HEIGHT - font.lineHeight) / 2 + 1;
        int left = getX() + MARGIN;
        int right = getX() + getWidth() - RIGHT_MARGIN - font.width(this.count);
        graphics.drawString(font, getMessage(), left, y, Print.INK, false);
        graphics.drawString(font, this.count, right, y, Print.INK, false);
        if (this.here)
            drawPin(graphics, getX(), y);
        // At the same places in every line, so that the dots stand below each other.
        for (int x = getX() + getWidth() - RIGHT_MARGIN - DOTS; x > left + font.width(getMessage()) + 1; x -= DOTS)
            if (x < right - 2)
                graphics.fill(x, y + font.lineHeight - 3, x + 1, y + font.lineHeight - 2, 0xFF000000 | Print.FADED_INK);
    }

    /** Marks a line as that of the waters around the reader. It fits into the margin. */
    static void drawPin(GuiGraphics graphics, int x, int y)
    {
        graphics.fill(x, y + 1, x + 3, y + 4, PIN);
        graphics.fill(x + 1, y + 4, x + 2, y + 6, PIN);
    }

    @Override
    public void playDownSound(SoundManager sounds)
    {
        sounds.play(SimpleSoundInstance.forUI(SoundEvents.BOOK_PAGE_TURN, 1.0F));
    }
}
