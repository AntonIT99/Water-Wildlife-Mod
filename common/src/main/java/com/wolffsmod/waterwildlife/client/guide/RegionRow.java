package com.wolffsmod.waterwildlife.client.guide;

import com.wolffsmod.waterwildlife.ecology.Realm;

import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.Font;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.resources.sounds.SimpleSoundInstance;
import net.minecraft.client.sounds.SoundManager;
import net.minecraft.sounds.SoundEvents;

/** A line in the table of contents that leads to the chapter of a realm. */
final class RegionRow extends Button
{
    static final int HEIGHT = 17;
    private static final int MARGIN = 4;
    private static final int UNDER_POINTER = 0x30704A1E;
    private static final int DOTS = 4;

    private final Realm realm;
    private final String count;

    RegionRow(int x, int y, Realm realm, String count, OnPress open)
    {
        super(x, y, GuideScreen.PRINT_WIDTH, HEIGHT, RangeMap.title(realm), open, DEFAULT_NARRATION);
        this.realm = realm;
        this.count = count;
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
        int right = getX() + getWidth() - MARGIN - font.width(this.count);
        graphics.drawString(font, getMessage(), left, y, Print.INK, false);
        graphics.drawString(font, this.count, right, y, Print.INK, false);
        // At the same places in every line, so that the dots stand below each other.
        for (int x = getX() + getWidth() - MARGIN - DOTS; x > left + font.width(getMessage()) + 1; x -= DOTS)
            if (x < right - 2)
                graphics.fill(x, y + font.lineHeight - 3, x + 1, y + font.lineHeight - 2, 0xFF000000 | Print.FADED_INK);
    }

    @Override
    public void playDownSound(SoundManager sounds)
    {
        sounds.play(SimpleSoundInstance.forUI(SoundEvents.BOOK_PAGE_TURN, 1.0F));
    }
}
