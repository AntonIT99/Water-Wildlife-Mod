package com.wolffsmod.waterwildlife.client.guide;

import com.mojang.blaze3d.platform.InputConstants;
import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.ecology.WaterKind;
import com.wolffsmod.waterwildlife.guide.Journal;
import com.wolffsmod.waterwildlife.platform.Backdrop;
import com.wolffsmod.waterwildlife.registry.WildSpecies;
import com.wolffsmod.waterwildlife.registry.WildlifeEntities;
import org.jetbrains.annotations.Nullable;

import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.Renderable;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.gui.screens.inventory.PageButton;
import net.minecraft.network.chat.CommonComponents;
import net.minecraft.network.chat.Component;
import net.minecraft.network.chat.ComponentUtils;
import net.minecraft.resources.ResourceLocation;

import java.util.ArrayList;
import java.util.List;

/**
 * The open field guide. First come the lists of species, fresh water on the left and salt water on the
 * right, then two pages for each species.
 */
public final class GuideScreen extends Screen
{
    private static final ResourceLocation BOOK = WaterWildlife.id("textures/gui/field_guide.png");
    private static final int TEXTURE_WIDTH = 512;
    private static final int TEXTURE_HEIGHT = 256;
    private static final int BOOK_WIDTH = 304;
    /** With the buttons below it just fits the smallest window of 240. */
    private static final int BOOK_HEIGHT = 212;
    /** Where the print begins on either page, and how much room it has. */
    private static final int LEFT = 17;
    private static final int RIGHT = 165;
    private static final int TOP = 14;
    static final int PRINT_WIDTH = 122;
    private static final int FOOT = 191;

    private static final int LIST_TOP = 38;
    private static final int ROWS = 9;

    private final Journal journal;
    private final List<WildSpecies> fresh;
    private final List<WildSpecies> salt;
    /** In the order of their pages. */
    private final List<WildSpecies> species;
    private final int listSpreads;
    /** Which two pages are open. */
    private int spread;
    @Nullable
    private Portrait portrait;

    public GuideScreen(Journal journal)
    {
        super(Component.translatable("item.waterwildlife.field_guide"));
        this.journal = journal;
        this.fresh = livingIn(false);
        this.salt = livingIn(true);
        this.species = new ArrayList<>(this.fresh);
        this.salt.stream().filter(one -> !this.fresh.contains(one)).forEach(this.species::add);
        this.listSpreads = Math.max(1, (Math.max(this.fresh.size(), this.salt.size()) + ROWS - 1) / ROWS);
    }

    /** Opens at the pages of one species instead of the lists. */
    public GuideScreen(Journal journal, WildSpecies species)
    {
        this(journal);
        this.spread = this.listSpreads + this.species.indexOf(species);
    }

    /** A wanderer between both, such as an eel, is in both lists. */
    private static List<WildSpecies> livingIn(boolean salt)
    {
        return WildlifeEntities.species().stream().filter(species -> species.habitat().abundance().keySet().stream().anyMatch(water -> water.isSalt() == salt)).toList();
    }

    // ---- turning pages

    @Override
    protected void init()
    {
        int x = bookX();
        int y = bookY();
        if (this.spread > 0)
            addRenderableWidget(new PageButton(x + LEFT - 5, y + FOOT, false, button -> turnTo(this.spread - 1), true));
        if (this.spread < lastSpread())
            addRenderableWidget(new PageButton(x + BOOK_WIDTH - LEFT - 18, y + FOOT, true, button -> turnTo(this.spread + 1), true));
        addRenderableWidget(Button.builder(CommonComponents.GUI_DONE, button -> onClose()).bounds(this.width / 2 + 2, y + BOOK_HEIGHT + 4, 120, 20).build());
        Button contents = Button.builder(Component.translatable("guide.waterwildlife.contents"), button -> turnTo(0)).bounds(this.width / 2 - 122, y + BOOK_HEIGHT + 4, 120, 20).build();
        contents.active = this.spread > 0;
        addRenderableWidget(contents);

        WildSpecies shown = shown();
        if (shown == null)
        {
            this.portrait = null;
            addRows(this.fresh, x + LEFT);
            addRows(this.salt, x + RIGHT);
        }
        else if (this.portrait == null || this.portrait.species() != shown)
        {
            this.portrait = new Portrait(shown, this.minecraft.level, this.journal.entry(shown.id()) == null);
        }
    }

    private void addRows(List<WildSpecies> list, int x)
    {
        List<WildSpecies> rows = list.subList(Math.min(list.size(), this.spread * ROWS), Math.min(list.size(), (this.spread + 1) * ROWS));
        for (int i = 0; i < rows.size(); i++)
        {
            WildSpecies one = rows.get(i);
            addRenderableWidget(
                new SpeciesRow(x, bookY() + LIST_TOP + i * SpeciesRow.HEIGHT, one, this.journal.entry(one.id()) != null, button -> turnTo(this.listSpreads + this.species.indexOf(one))));
        }
    }

    private void turnTo(int next)
    {
        this.spread = Math.max(0, Math.min(lastSpread(), next));
        rebuildWidgets();
    }

    private int lastSpread()
    {
        return this.listSpreads + this.species.size() - 1;
    }

    /** The species whose pages are open, or null in the lists. */
    @Nullable
    private WildSpecies shown()
    {
        return this.spread < this.listSpreads ? null : this.species.get(this.spread - this.listSpreads);
    }

    @Override
    public boolean keyPressed(int key, int scanCode, int modifiers)
    {
        if (key == InputConstants.KEY_PAGEUP || key == InputConstants.KEY_LEFT)
            turnTo(this.spread - 1);
        else if (key == InputConstants.KEY_PAGEDOWN || key == InputConstants.KEY_RIGHT)
            turnTo(this.spread + 1);
        else
            return super.keyPressed(key, scanCode, modifiers);
        return true;
    }

    @Override
    public boolean isPauseScreen()
    {
        return false;
    }

    @Override
    public void tick()
    {
        if (this.portrait != null)
            this.portrait.tick();
    }

    // ---- drawing

    private int bookX()
    {
        return (this.width - BOOK_WIDTH) / 2;
    }

    private int bookY()
    {
        return Math.max(2, (this.height - BOOK_HEIGHT - 24) / 2);
    }

    /** Not vanilla's own order, which would draw the later version's blur over the book. */
    @Override
    public void render(GuiGraphics graphics, int mouseX, int mouseY, float partialTick)
    {
        Backdrop.draw(this, graphics, mouseX, mouseY, partialTick);
        graphics.blit(BOOK, bookX(), bookY(), 0.0F, 0.0F, BOOK_WIDTH, BOOK_HEIGHT, TEXTURE_WIDTH, TEXTURE_HEIGHT);
        Print left = new Print(graphics, this.font, bookX() + LEFT, bookY() + TOP);
        Print right = new Print(graphics, this.font, bookX() + RIGHT, bookY() + TOP);
        WildSpecies shown = shown();
        if (shown == null)
        {
            printListHead(left, "guide.waterwildlife.fresh_water", this.fresh);
            printListHead(right, "guide.waterwildlife.salt_water", this.salt);
        }
        else
        {
            SpeciesPages.print(left, right, shown, this.journal.entry(shown.id()), this.portrait, partialTick);
        }
        for (Renderable widget : this.renderables)
            widget.render(graphics, mouseX, mouseY, partialTick);
        int fromLeft = mouseX - right.x;
        int fromFoot = right.foot() - mouseY;
        if (shown != null && this.journal.entry(shown.id()) != null && fromLeft >= 0 && fromLeft < RangeMap.WIDTH && fromFoot > 0 && fromFoot <= RangeMap.HEIGHT)
            graphics.renderTooltip(this.font, RangeMap.names(shown), mouseX, mouseY);
    }

    private void printListHead(Print page, String title, List<WildSpecies> list)
    {
        long seen = list.stream().filter(species -> this.journal.entry(species.id()) != null).count();
        page.heading(Component.translatable(title));
        page.text(Component.translatable("guide.waterwildlife.seen", seen, list.size()));
    }

    /** What kinds of water a species lives in, separated by commas. */
    static Component waters(WildSpecies species)
    {
        List<Component> names = new ArrayList<>();
        for (WaterKind water : WaterKind.values())
            if (species.habitat().abundanceIn(water) > 0.0)
                names.add(Component.translatable("guide.waterwildlife.water." + water.id()));
        return ComponentUtils.formatList(names, Component.literal(", "));
    }
}
