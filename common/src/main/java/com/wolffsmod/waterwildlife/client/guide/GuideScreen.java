package com.wolffsmod.waterwildlife.client.guide;

import com.mojang.blaze3d.platform.InputConstants;
import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.ecology.Realm;
import com.wolffsmod.waterwildlife.ecology.WaterKind;
import com.wolffsmod.waterwildlife.ecology.Waters;
import com.wolffsmod.waterwildlife.guide.Journal;
import com.wolffsmod.waterwildlife.guide.LocalWaters;
import com.wolffsmod.waterwildlife.platform.Backdrop;
import com.wolffsmod.waterwildlife.platform.PagedScreen;
import com.wolffsmod.waterwildlife.registry.WildSpecies;
import com.wolffsmod.waterwildlife.registry.WildlifeEntities;
import org.jetbrains.annotations.Nullable;
import org.lwjgl.glfw.GLFW;

import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.Renderable;
import net.minecraft.client.gui.screens.inventory.PageButton;
import net.minecraft.network.chat.CommonComponents;
import net.minecraft.network.chat.Component;
import net.minecraft.network.chat.ComponentUtils;
import net.minecraft.resources.ResourceLocation;

import java.lang.ref.WeakReference;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;
import java.util.Map;

/**
 * The open field guide. First comes the table of contents, continents on the left and seas on the right, then a
 * chapter with the list of species for each of them, then two pages for each species. What is typed into the search field
 * of the contents puts the species found in place of the regions.
 */
public final class GuideScreen extends PagedScreen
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
    /** Between the regions and the two lines at the foot of the page. */
    private static final int SEARCH_TOP = 150;
    private static final int FOUND_LEFT = (SEARCH_TOP - LIST_TOP) / SpeciesRow.HEIGHT;
    private static final int FOUND_RIGHT = (FOOT - LIST_TOP) / SpeciesRow.HEIGHT;

    /** What was open when the book was last closed, for as long as the player stays in that world. */
    @Nullable
    private static Place bookmark;
    private static WeakReference<Object> bookmarkWorld = new WeakReference<>(null);

    private final Journal journal;
    /** What the waters around the reader belong to. */
    private final Map<Waters, Realm> here;
    /** In the order of their pages, whatever the lists show. */
    private final List<WildSpecies> species;
    private Chapters<WildSpecies> chapters;
    private int listSpreads;
    private Place place = Place.CONTENTS;
    /** What the search has found. */
    private List<WildSpecies> found = List.of();
    /** What was open before, the latest first. */
    private final Deque<Place> earlier = new ArrayDeque<>();
    /** Whether the wheel turned the last page. All that it turns at a stretch is one step back. */
    private boolean leafing;
    private double scrolled;
    /** The chapter that the reader went to. Another one may begin on the page beside it. */
    @Nullable
    private Realm chapter;
    /** The same one for as long as the book is open, so that typing goes on while the page around it changes. */
    @Nullable
    private SearchField search;
    @Nullable
    private Portrait portrait;

    /**
     * What is open.
     *
     * @param list
     *            which two pages of the lists, 0 for the table of contents
     * @param species
     *            the species whose pages are open, or null in the lists
     * @param query
     *            what is searched for in the table of contents, or nothing
     * @param found
     *            which two pages of what was found
     */
    private record Place(SpeciesFilter filter, int list, @Nullable WildSpecies species, String query, int found)
    {
        private static final Place CONTENTS = new Place(SpeciesFilter.ALL, 0, null, "", 0);

        private boolean isContents()
        {
            return this.list == 0 && this.species == null;
        }

        private boolean isSearch()
        {
            return isContents() && !this.query.isBlank();
        }
    }

    /** Opens at the pages of one species, or without one where the book was closed. */
    public GuideScreen(Journal journal, Map<Waters, Realm> here, @Nullable WildSpecies species)
    {
        super(Component.translatable("item.waterwildlife.field_guide"));
        this.journal = journal;
        this.here = here;
        this.chapters = chapters(SpeciesFilter.ALL);
        this.species = this.chapters.species();
        Place last = bookmark != null && bookmarkWorld.get() == Minecraft.getInstance().getConnection() ? bookmark : Place.CONTENTS;
        show(species == null ? last : new Place(last.filter(), 0, species, "", 0));
    }

    private Chapters<WildSpecies> chapters(SpeciesFilter filter)
    {
        return new Chapters<>(WildlifeEntities.species(), (FOOT - LIST_TOP_BELOW_MAP) / SpeciesRow.HEIGHT, (FOOT - LIST_TOP) / SpeciesRow.HEIGHT,
            one -> filter.shows(this.journal.entry(one.id()), one.isCatchable()));
    }

    @Override
    public void removed()
    {
        bookmark = this.place;
        bookmarkWorld = new WeakReference<>(Minecraft.getInstance().getConnection());
    }

    // ---- turning pages

    @Override
    protected void init()
    {
        int x = bookX();
        int y = bookY();
        if (canTurn(-1))
            addRenderableWidget(new PageButton(x + LEFT - 5, y + FOOT, false, button -> turn(-1, false), true));
        if (canTurn(1))
            addRenderableWidget(new PageButton(x + BOOK_WIDTH - LEFT - 18, y + FOOT, true, button -> turn(1, false), true));
        addRenderableWidget(Button.builder(CommonComponents.GUI_DONE, button -> onClose()).bounds(this.width / 2 + 2, y + BOOK_HEIGHT + 4, 120, 20).build());
        Button contents = Button.builder(Component.translatable("guide.waterwildlife.contents"), button -> go(placeAt(0), false)).bounds(this.width / 2 - 122, y + BOOK_HEIGHT + 4, 120, 20).build();
        contents.active = !this.place.isContents() || this.place.isSearch();
        addRenderableWidget(contents);
        if (!this.earlier.isEmpty())
            addRenderableWidget(new BackButton(x + 7, y + 3, button -> goBack()));

        if (this.search == null)
            this.search = new SearchField(this.font, this::typed);
        this.search.moveTo(x + LEFT, y + SEARCH_TOP);
        if (!this.search.getValue().equals(this.place.query()))
            this.search.setValue(this.place.query());

        WildSpecies shown = this.place.species();
        if (shown == null)
        {
            this.portrait = null;
            if (this.place.isSearch())
            {
                addRows(foundRows(0), x + LEFT, LIST_TOP);
                addRows(foundRows(1), x + RIGHT, LIST_TOP);
            }
            else if (this.place.isContents())
            {
                addRegions(false, x + LEFT);
                addRegions(true, x + RIGHT);
            }
            else
            {
                addRows(chapterPage(0), x + LEFT);
                addRows(chapterPage(1), x + RIGHT);
                addRenderableWidget(new FilterButton(x + 38, y + FOOT + 1, this.place.filter(), button -> filter(this.place.filter().next())));
            }
            if (this.place.isContents())
                addRenderableWidget(this.search);
        }
        else
        {
            boolean isSeen = this.journal.entry(shown.id()) != null;
            if (this.portrait == null || this.portrait.species() != shown)
                this.portrait = new Portrait(shown, this.minecraft.level, !isSeen);
            // Of one not seen yet, it would show more than the book does.
            if (isSeen)
                addRenderableWidget(new LookButton(x + LEFT, y + TOP, PRINT_WIDTH, SpeciesPages.PICTURE_HEIGHT, button -> this.minecraft.setScreen(new AnimalScreen(this, shown))));
        }
    }

    private void addRegions(boolean seas, int x)
    {
        int y = bookY() + CONTENTS_TOP;
        for (Realm realm : this.chapters.realms())
        {
            if (realm.isSea() != seas)
                continue;
            addRenderableWidget(new RegionRow(x, y, realm, count(this.chapters.of(realm)), here(realm), button -> openChapter(realm)));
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
        int page = (this.place.list() - 1) * 2 + side;
        return this.place.list() == 0 || page >= this.chapters.pages().size() ? null : this.chapters.pages().get(page);
    }

    /** Those found that stand on the left page, 0, or on the right one, 1. */
    private List<WildSpecies> foundRows(int side)
    {
        int from = this.place.found() * (FOUND_LEFT + FOUND_RIGHT) + side * FOUND_LEFT;
        int to = from + (side == 0 ? FOUND_LEFT : FOUND_RIGHT);
        return this.found.subList(Math.min(from, this.found.size()), Math.min(to, this.found.size()));
    }

    private void addRows(@Nullable Chapters.Page<WildSpecies> page, int x)
    {
        if (page != null)
            addRows(page.rows(), x, page.first() ? LIST_TOP_BELOW_MAP : LIST_TOP);
    }

    private void addRows(List<WildSpecies> rows, int x, int top)
    {
        for (int i = 0; i < rows.size(); i++)
        {
            WildSpecies one = rows.get(i);
            addRenderableWidget(new SpeciesRow(x, bookY() + top + i * SpeciesRow.HEIGHT, one, this.journal.entry(one.id()), button -> open(one)));
        }
    }

    private void openChapter(Realm realm)
    {
        this.chapter = realm;
        go(placeAt(spreadOf(realm)), false);
    }

    private void open(WildSpecies one)
    {
        go(placeAt(this.listSpreads + this.species.indexOf(one)), false);
    }

    /** The place that so many turns of a page from the table of contents lead to. */
    private Place placeAt(int spread)
    {
        boolean isList = spread < this.listSpreads;
        return new Place(this.place.filter(), isList ? spread : 0, isList ? null : this.species.get(spread - this.listSpreads), "", 0);
    }

    private int spread()
    {
        return this.place.species() == null ? this.place.list() : this.listSpreads + this.species.indexOf(this.place.species());
    }

    private int spreadOf(Realm realm)
    {
        return 1 + this.chapters.firstPage(realm) / 2;
    }

    /** What was found is leafed through by itself and does not lead on into the chapters. */
    private boolean canTurn(int step)
    {
        int target = (this.place.isSearch() ? this.place.found() : spread()) + step;
        int end = this.place.isSearch() ? (this.found.size() - 1) / (FOUND_LEFT + FOUND_RIGHT) : this.listSpreads + this.species.size() - 1;
        return target >= 0 && target <= end;
    }

    private void turn(int step, boolean byWheel)
    {
        // Keys and wheel also turn at either end of the book, where nothing changes.
        if (!canTurn(step))
            return;
        if (!this.place.isSearch())
        {
            go(placeAt(spread() + step), byWheel);
            return;
        }
        this.place = new Place(this.place.filter(), 0, null, this.place.query(), this.place.found() + step);
        redraw();
    }

    private void go(Place next, boolean byWheel)
    {
        if (next.equals(this.place))
            return;
        if (!byWheel || !this.leafing)
            this.earlier.push(this.place);
        this.leafing = byWheel;
        show(next);
        redraw();
    }

    private void goBack()
    {
        Place last = this.earlier.pop();
        this.leafing = false;
        // The contents look the same with every filter, so one that was chosen meanwhile stays.
        show(last.isContents() ? new Place(this.place.filter(), 0, null, last.query(), last.found()) : last);
        redraw();
    }

    private void show(Place next)
    {
        this.chapters = chapters(next.filter());
        this.listSpreads = 1 + (this.chapters.pages().size() + 1) / 2;
        // Only what the player has seen, or the search would tell what the lists keep secret.
        this.found = NameSearch.find(this.species.stream().filter(one -> this.journal.entry(one.id()) != null).toList(), next.query(),
            one -> one.type().get().getDescription().getString() + " " + one.biology().scientificName());
        // A filtered list may have become shorter since the book was closed.
        this.place = new Place(next.filter(), Math.min(next.list(), this.listSpreads - 1), next.species(), next.query(), next.found());
    }

    /** Stays in the chapter that is open: the one the reader went to if it is in view, or else the one on the left. */
    private void filter(SpeciesFilter next)
    {
        Chapters.Page<WildSpecies> left = chapterPage(0);
        Chapters.Page<WildSpecies> right = chapterPage(1);
        if (right == null || right.realm() != this.chapter)
            this.chapter = left.realm();
        show(new Place(next, this.place.list(), null, "", 0));
        this.place = placeAt(spreadOf(this.chapter));
        redraw();
    }

    private void typed(String query)
    {
        if (query.equals(this.place.query()) || !this.place.isContents())
            return;
        show(new Place(this.place.filter(), 0, null, query, 0));
        redraw();
    }

    private void redraw()
    {
        boolean typing = isTyping();
        rebuildWidgets();
        if (typing && this.place.isContents())
            setFocused(this.search);
    }

    private boolean isTyping()
    {
        return this.search != null && this.search.isFocused();
    }

    private void startSearch()
    {
        if (!this.place.isContents())
            go(placeAt(0), false);
        setFocused(this.search);
        this.search.selectAll();
    }

    @Override
    public boolean keyPressed(int key, int scanCode, int modifiers)
    {
        // While typing, the arrows move the cursor.
        if (key == InputConstants.KEY_PAGEUP || key == InputConstants.KEY_LEFT && !isTyping())
            turn(-1, false);
        else if (key == InputConstants.KEY_PAGEDOWN || key == InputConstants.KEY_RIGHT && !isTyping())
            turn(1, false);
        else if (key == InputConstants.KEY_F && (modifiers & (Minecraft.ON_OSX ? GLFW.GLFW_MOD_SUPER : GLFW.GLFW_MOD_CONTROL)) != 0)
            startSearch();
        else if ((key == InputConstants.KEY_RETURN || key == InputConstants.KEY_NUMPADENTER) && isTyping() && !this.found.isEmpty())
            open(foundRows(0).get(0));
        else
            return super.keyPressed(key, scanCode, modifiers);
        return true;
    }

    @Override
    public void scrolled(double amount)
    {
        this.scrolled += amount;
        if (Math.abs(this.scrolled) < 1.0)
            return;
        turn(this.scrolled > 0.0 ? -1 : 1, true);
        this.scrolled = 0.0;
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
        WildSpecies shown = this.place.species();
        if (this.place.isSearch())
        {
            printFound(left);
        }
        else if (this.place.isContents())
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
        if (this.place.isContents() && !this.place.isSearch() && mouseX >= left.x && mouseX < left.x + PRINT_WIDTH && mouseY >= left.foot() && mouseY < left.foot() + this.font.lineHeight)
            graphics.renderComponentTooltip(this.font, EventNotes.lines(this.journal), mouseX, mouseY);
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
        // Below the foot, where the other pages have their arrow.
        left.toFoot(0);
        left.text(EventNotes.summary(this.journal));
        right.heading(Component.translatable("guide.waterwildlife.salt_water"));
        // All that have a chapter, or only the one under the pointer.
        List<Realm> pointed = children().stream().filter(child -> child instanceof RegionRow row && row.isHoveredOrFocused()).map(child -> ((RegionRow) child).realm()).toList();
        RangeMap.draw(right.graphics, right.x, right.foot() - RangeMap.HEIGHT, pointed.isEmpty() ? this.chapters.realms() : pointed);
    }

    private void printFound(Print left)
    {
        left.heading(Component.translatable("guide.waterwildlife.search.found"), String.valueOf(this.found.size()));
        left.space(4);
        if (this.found.isEmpty())
            left.text(Component.translatable("guide.waterwildlife.search.nothing"));
    }

    private void printChapter(Print print, @Nullable Chapters.Page<WildSpecies> page)
    {
        if (page == null)
            return;
        print.heading(RangeMap.title(page.realm()), count(this.chapters.of(page.realm())));
        print.space(2);
        if (page.first())
            RangeMap.draw(print.graphics, print.x, print.y(), List.of(page.realm()));
        if (page.rows().isEmpty())
        {
            print.space(RangeMap.HEIGHT + 4);
            print.faded(Component.translatable("guide.waterwildlife.filter.none"));
        }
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
