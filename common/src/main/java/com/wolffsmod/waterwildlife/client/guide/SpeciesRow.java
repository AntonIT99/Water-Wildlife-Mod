package com.wolffsmod.waterwildlife.client.guide;

import com.mojang.blaze3d.systems.RenderSystem;
import com.wolffsmod.waterwildlife.guide.Journal;
import com.wolffsmod.waterwildlife.item.FishStacks;
import com.wolffsmod.waterwildlife.registry.WildSpecies;
import com.wolffsmod.waterwildlife.registry.WildlifeItems;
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
import net.minecraft.util.FormattedCharSequence;
import net.minecraft.world.item.ItemStack;

import java.util.List;

/** A line in the list of species that leads to its pages. */
final class SpeciesRow extends Button
{
    static final int HEIGHT = 17;
    private static final int ICON = 16;
    private static final int UNDER_POINTER = 0x30704A1E;
    /** A fish hook, one row of pixels after the other. */
    private static final String[] HOOK = {"...##", "...##", "...#.", "...#.", "#..#.", "##.#.", "#..#.", ".##.."};

    private final ItemStack icon;
    private final boolean known;
    private final boolean caught;

    SpeciesRow(int x, int y, WildSpecies species, @Nullable Journal.Entry entry, OnPress open)
    {
        super(x, y, GuideScreen.PRINT_WIDTH, HEIGHT, entry != null ? species.type().get().getDescription() : Component.translatable("guide.waterwildlife.unknown"), open, DEFAULT_NARRATION);
        this.icon = new ItemStack(WildlifeItems.fish(species));
        this.known = entry != null;
        this.caught = entry != null && entry.isCaught();
        if (this.caught)
            setTooltip(Tooltip.create(Component.translatable("guide.waterwildlife.longest_catch", entry.day()).append("\n").append(FishStacks.size(species.biology(), entry.longest()))));
    }

    @Override
    protected void renderWidget(GuiGraphics graphics, int mouseX, int mouseY, float partialTick)
    {
        if (isHoveredOrFocused())
            graphics.fill(getX(), getY(), getX() + getWidth(), getY() + getHeight(), UNDER_POINTER);
        if (!this.known)
            RenderSystem.setShaderColor(0.0F, 0.0F, 0.0F, 1.0F);
        graphics.renderItem(this.icon, getX(), getY());
        RenderSystem.setShaderColor(1.0F, 1.0F, 1.0F, 1.0F);
        if (this.caught)
            drawHook(graphics, getX() - HOOK[0].length() - 1, getY() + (HEIGHT - HOOK.length) / 2);
        // A long name takes two lines beside its icon.
        Font font = Minecraft.getInstance().font;
        List<FormattedCharSequence> lines = Print.splitName(font, getMessage(), getWidth() - ICON - 4);
        int y = getY() + (lines.size() > 1 ? 0 : 5);
        for (FormattedCharSequence line : lines.subList(0, Math.min(2, lines.size())))
        {
            graphics.drawString(font, line, getX() + ICON + 4, y, this.known ? Print.INK : Print.FADED_INK, false);
            y += font.lineHeight;
        }
    }

    /** Marks what was caught. It stands in the margin, for a long name needs all of the line. */
    private static void drawHook(GuiGraphics graphics, int x, int y)
    {
        for (int row = 0; row < HOOK.length; row++)
            for (int column = 0; column < HOOK[row].length(); column++)
                if (HOOK[row].charAt(column) == '#')
                    graphics.fill(x + column, y + row, x + column + 1, y + row + 1, 0xFF000000 | Print.HEADING_INK);
    }

    @Override
    public void playDownSound(SoundManager sounds)
    {
        sounds.play(SimpleSoundInstance.forUI(SoundEvents.BOOK_PAGE_TURN, 1.0F));
    }
}
