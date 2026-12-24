package com.wolffsmod.waterwildlife.client.guide;

import com.mojang.blaze3d.platform.InputConstants;
import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.ecology.Realm;
import com.wolffsmod.waterwildlife.ecology.WaterKind;
import com.wolffsmod.waterwildlife.ecology.Waters;
import com.wolffsmod.waterwildlife.guide.Journal;
import com.wolffsmod.waterwildlife.guide.LocalWaters;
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

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;
import java.util.Map;

/**
 * The open field guide. First comes the table of contents, continents on the left and seas on the right, then a
 * chapter with the list of species for each of them, then two pages for each species.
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

    private static final int CONTENTS_TOP = 27;
    private static final int LIST_TOP = 27;
    private static final int LIST_TOP_BELOW_MAP = 70;

    private final Journal journal;
    /** What the waters around the reader belong to. */
    private final Map<Waters, Realm> here;
    private final Chapters<WildSpecies> chapters;
    /** In the order of their pages. */
    private final List<WildSpecies> species;
    private final int listSpreads;
    /** Which two pages are open. */
    private int spread;
    /** What was open before, the latest first. */
    private final Deque<Integer> earlier = new ArrayDeque<>();
    @Nullable
    private Portrait portrait;

    /** Opens at the pages of one species, or at the table of contents without one. */
    public GuideScreen(Journal journal, Map<Waters, Realm> here, @Nullable WildSpecies species)
    {
        super(Component.translatable("item.waterwildlife.field_guide"));
        this.journal = journal;
        this.here = here;
        this.chapters = new Chapters<>(WildlifeEntities.species(), (FOOT - LIST_TOP_BELOW_MAP) / SpeciesRow.HEIGHT, (FOOT - LIST_TOP) / SpeciesRow.HEIGHT);
        this.species = this.chapters.species();
        this.listSpreads = 1 + (this.chapters.pages().size() + 1) / 2;
        this.spread = species == null ? 0 : spreadOf(species);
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
        if (!this.earlier.isEmpty())
            addRenderableWidget(new BackButton(x + 7, y + 3, button -> goBack()));

        WildSpecies shown = shown();
        if (shown == null)
        {
            this.portrait = null;
            if (this.spread == 0)
            {
                addRegions(false, x + LEFT);
                addRegions(true, x + RIGHT);
            }
            addRows(chapterPage(0), x + LEFT);
            addRows(chapterPage(1), x + RIGHT);
        }
        else if (this.portrait == null || this.portrait.species() != shown)
        {
            this.portrait = new Portrait(shown, this.minecraft.level, this.journal.entry(shown.id()) == null);
        }
    }

    private void addRegions(boolean seas, int x)
    {
        int y = bookY() + CONTENTS_TOP;
        for (Realm realm : this.chapters.realms())
        {
            if (realm.isSea() != seas)
                continue;
            addRenderableWidget(new RegionRow(x, y, realm, count(this.chapters.of(realm)), here(realm), button -> turnTo(1 + this.chapters.firstPage(realm) / 2)));
            y += RegionRow.HEIGHT;
        }
    }

    /** What is said about the waters around the reader that belong to a realm, or null if there are none. */
    @Nullable
    private Component here(Realm realm)
    {
        List<Component> texts = this.here.entrySet().stream().filter(entry -> entry.getValue() == realm).map(entry -> LocalWaters.text(entry.getKey(), realm)).toList();
        return texts.isEmpty() ? null : ComponentUtils.formatList(texts, Component.literal("\n"), text -> text);
    }

    /** What is on the left page, 0, or on the right one, 1. Null if that is no page of a chapter. */
    @Nullable
    private Chapters.Page<WildSpecies> chapterPage(int side)
    {
        int page = (this.spread - 1) * 2 + side;
        return this.spread == 0 || page >= this.chapters.pages().size() ? null : this.chapters.pages().get(page);
    }

    private void addRows(@Nullable Chapters.Page<WildSpecies> page, int x)
    {
        if (page == null)
            return;
        int top = bookY() + (page.first() ? LIST_TOP_BELOW_MAP : LIST_TOP);
        for (int i = 0; i < page.rows().size(); i++)
        {
            WildSpecies one = page.rows().get(i);
            addRenderableWidget(new SpeciesRow(x, top + i * SpeciesRow.HEIGHT, one, this.journal.entry(one.id()) != null, button -> turnTo(spreadOf(one))));
        }
    }

    private void turnTo(int next)
    {
        int target = Math.max(0, Math.min(lastSpread(), next));
        // The keys also turn at either end of the book, where nothing changes.
        if (target == this.spread)
            return;
        this.earlier.push(this.spread);
        this.spread = target;
        rebuildWidgets();
    }

    private void goBack()
    {
        this.spread = this.earlier.pop();
        rebuildWidgets();
    }

    private int spreadOf(WildSpecies one)
    {
        return this.listSpreads + this.species.indexOf(one);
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
        if (this.spread == 0)
        {
            printContents(left, right);
        }
        else if (shown == null)
        {
            printChapter(left, chapterPage(0));
            printChapter(right, chapterPage(1));
        }
        else
        {
            SpeciesPages.print(left, right, shown, this.journal.entry(shown.id()), this.portrait, partialTick);
        }
        for (Renderable widget : this.renderables)
            widget.render(graphics, mouseX, mouseY, partialTick);
        int fromLeft = mouseX - right.x;
        int fromFoot = right.foot() - mouseY;
        if (shown != null && fromLeft >= 0 && fromLeft < RangeMap.WIDTH && fromFoot > 0 && fromFoot <= RangeMap.HEIGHT)
            graphics.renderTooltip(this.font, RangeMap.names(shown), mouseX, mouseY);
    }

    private void printContents(Print left, Print right)
    {
        left.heading(Component.translatable("guide.waterwildlife.fresh_water"));
        if (!this.here.isEmpty())
        {
            left.toFoot(2);
            RegionRow.drawPin(left.graphics, left.x, left.y());
            left.fact(Component.translatable("guide.waterwildlife.waters_around"));
        }
        left.toFoot(1);
        left.text(Component.translatable("guide.waterwildlife.seen", seen(this.species), this.species.size()));
        right.heading(Component.translatable("guide.waterwildlife.salt_water"));
        // All that have a chapter, or only the one under the pointer.
        List<Realm> pointed = children().stream().filter(child -> child instanceof RegionRow row && row.isHoveredOrFocused()).map(child -> ((RegionRow) child).realm()).toList();
        RangeMap.draw(right.graphics, right.x, right.foot() - RangeMap.HEIGHT, pointed.isEmpty() ? this.chapters.realms() : pointed);
    }

    private void printChapter(Print print, @Nullable Chapters.Page<WildSpecies> page)
    {
        if (page == null)
            return;
        print.heading(RangeMap.title(page.realm()), count(this.chapters.of(page.realm())));
        print.space(2);
        if (page.first())
            RangeMap.draw(print.graphics, print.x, print.y(), List.of(page.realm()));
    }

    private long seen(List<WildSpecies> list)
    {
        return list.stream().filter(species -> this.journal.entry(species.id()) != null).count();
    }

    private String count(List<WildSpecies> list)
    {
        return seen(list) + "/" + list.size();
    }

    /** What kinds of water a species lives in, separated by commas. */
    static Component waters(WildSpecies species)
    {
        List<Component> names = new ArrayList<>();
        for (WaterKind water : WaterKind.values())
            // River mouths are named only for those of the coast that enter no rivers. Of the others they go without saying.
            if (species.habitat().abundanceIn(water) > 0.0)
                names.add(Component.translatable("guide.waterwildlife.water." + water.id()));
        return ComponentUtils.formatList(names, Component.literal(", "));
    }
}
