package com.wolffsmod.waterwildlife.client.aquarium;

import com.wolffsmod.waterwildlife.aquarium.AquariumMenu;
import com.wolffsmod.waterwildlife.aquarium.AquariumNews;
import com.wolffsmod.waterwildlife.platform.ScrolledScreen;
import org.jetbrains.annotations.Nullable;

import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.components.Button;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.network.chat.Component;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.util.FormattedCharSequence;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.player.Inventory;
import net.minecraft.world.inventory.Slot;
import net.minecraft.world.item.ItemStack;

import java.util.ArrayList;
import java.util.List;

/** Who lives in an aquarium, on the left, and how the chosen ones fare, beside them. */
public final class AquariumScreen extends ScrolledScreen<AquariumMenu>
{
    private static final int WIDTH = 222;
    private static final int HEIGHT = 228;
    private static final int LIST_X = 7;
    private static final int LIST_Y = 18;
    private static final int LIST_WIDTH = 22;
    private static final int ROW = 18;
    private static final int ROWS = 5;
    private static final int LIST_HEIGHT = ROWS * ROW;
    private static final int TEXT_X = LIST_X + LIST_WIDTH + 3;
    private static final int TEXT_WIDTH = WIDTH - TEXT_X - LIST_X;
    private static final int MARGIN = 4;
    private static final int LINE = 10;
    private static final int LIGHT_WIDTH = 72;

    /** As in vanilla's windows. */
    private static final int EDGE = 0xFF000000;
    private static final int FACE = 0xFFC6C6C6;
    private static final int BRIGHT = 0xFFFFFFFF;
    private static final int SHADE = 0xFF555555;
    private static final int SLOT = 0xFF8B8B8B;
    private static final int SLOT_SHADE = 0xFF373737;
    private static final int LABEL = 0xFF404040;
    /** Dark, so that the colours of the lines can be read. */
    private static final int PAPER = 0xFF1E2A30;
    private static final int CHOSEN = 0xFF4F7F8F;

    @Nullable
    private AquariumNews news;
    @Nullable
    private String chosen;
    private int firstRow;
    private int firstLine;
    @Nullable
    private Button light;

    public AquariumScreen(AquariumMenu menu, Inventory inventory, Component title)
    {
        super(menu, inventory, title);
        this.imageWidth = WIDTH;
        this.imageHeight = HEIGHT;
        this.inventoryLabelX = AquariumMenu.INVENTORY_X;
        this.inventoryLabelY = AquariumMenu.INVENTORY_Y - 11;
    }

    @Override
    protected void init()
    {
        super.init();
        this.light = addRenderableWidget(Button.builder(lightLabel(), button -> press(AquariumMenu.LIGHT_BUTTON))
            .bounds(this.leftPos + WIDTH - LIST_X - LIGHT_WIDTH, this.topPos + AquariumMenu.FOOD_Y - 2, LIGHT_WIDTH, 20).build());
    }

    private void press(int button)
    {
        if (this.minecraft != null && this.minecraft.gameMode != null)
            this.minecraft.gameMode.handleInventoryButtonClick(this.menu.containerId, button);
    }

    private Component lightLabel()
    {
        return Component.translatable("container.waterwildlife.aquarium.light." + (this.menu.isLit() ? "on" : "off"));
    }

    /** What the server says about it now. */
    public void show(AquariumNews latest)
    {
        this.news = latest;
        if (chosen() == null)
            choose(latest.residents().isEmpty() ? null : latest.residents().get(0).item());
        this.firstRow = Mth.clamp(this.firstRow, 0, Math.max(0, latest.residents().size() - ROWS));
    }

    private void choose(@Nullable String item)
    {
        this.chosen = item;
        this.firstLine = 0;
    }

    private List<AquariumNews.Resident> residents()
    {
        return this.news == null ? List.of() : this.news.residents();
    }

    @Nullable
    private AquariumNews.Resident chosen()
    {
        return residents().stream().filter(resident -> resident.item().equals(this.chosen)).findFirst().orElse(null);
    }

    @Override
    protected void containerTick()
    {
        super.containerTick();
        if (this.light != null)
            this.light.setMessage(lightLabel());
    }

    // ---- mouse

    @Override
    public boolean mouseClicked(double mouseX, double mouseY, int button)
    {
        int row = rowAt(mouseX, mouseY);
        if (row < 0)
            return super.mouseClicked(mouseX, mouseY, button);
        choose(residents().get(row).item());
        return true;
    }

    /** The place in the list of animals under the mouse, or -1. */
    private int rowAt(double mouseX, double mouseY)
    {
        double x = mouseX - this.leftPos - LIST_X;
        double y = mouseY - this.topPos - LIST_Y;
        if (x < 0.0 || x >= LIST_WIDTH || y < 0.0 || y >= LIST_HEIGHT)
            return -1;
        int row = this.firstRow + (int) y / ROW;
        return row < residents().size() ? row : -1;
    }

    @Override
    protected boolean scrolled(double mouseX, double mouseY, double amount)
    {
        double x = mouseX - this.leftPos;
        double y = mouseY - this.topPos;
        if (y < LIST_Y || y >= LIST_Y + LIST_HEIGHT || x < LIST_X || x >= WIDTH - LIST_X)
            return false;
        int step = amount > 0.0 ? -1 : 1;
        if (x < TEXT_X)
            this.firstRow = Mth.clamp(this.firstRow + step, 0, Math.max(0, residents().size() - ROWS));
        else
            this.firstLine = Mth.clamp(this.firstLine + step, 0, Math.max(0, lines().size() - linesShown()));
        return true;
    }

    // ---- drawing

    private static int linesShown()
    {
        return (LIST_HEIGHT - 2 * MARGIN + 1) / LINE;
    }

    private List<FormattedCharSequence> lines()
    {
        List<Component> text = new ArrayList<>();
        AquariumNews.Resident resident = chosen();
        if (resident != null)
            text.addAll(resident.lines());
        else if (this.news != null)
            text.add(Component.translatable("container.waterwildlife.aquarium.nobody"));
        List<FormattedCharSequence> lines = new ArrayList<>();
        text.forEach(line -> lines.addAll(this.font.split(line, TEXT_WIDTH - 2 * MARGIN)));
        return lines;
    }

    @Override
    protected void renderBg(GuiGraphics graphics, float partialTick, int mouseX, int mouseY)
    {
        int left = this.leftPos;
        int top = this.topPos;
        graphics.fill(left, top + 1, left + WIDTH, top + HEIGHT - 1, EDGE);
        graphics.fill(left + 1, top, left + WIDTH - 1, top + HEIGHT, EDGE);
        graphics.fill(left + 1, top + 1, left + WIDTH - 1, top + HEIGHT - 1, FACE);
        graphics.fill(left + 1, top + 1, left + WIDTH - 2, top + 3, BRIGHT);
        graphics.fill(left + 1, top + 1, left + 3, top + HEIGHT - 2, BRIGHT);
        graphics.fill(left + 2, top + HEIGHT - 3, left + WIDTH - 1, top + HEIGHT - 1, SHADE);
        graphics.fill(left + WIDTH - 3, top + 2, left + WIDTH - 1, top + HEIGHT - 1, SHADE);
        for (Slot slot : this.menu.slots)
            hollow(graphics, left + slot.x - 1, top + slot.y - 1, 18, 18, SLOT);
        hollow(graphics, left + LIST_X, top + LIST_Y, LIST_WIDTH, LIST_HEIGHT, PAPER);
        hollow(graphics, left + TEXT_X, top + LIST_Y, TEXT_WIDTH, LIST_HEIGHT, PAPER);
        drawResidents(graphics, left + LIST_X, top + LIST_Y);
        drawText(graphics, left + TEXT_X, top + LIST_Y);
    }

    private static void hollow(GuiGraphics graphics, int x, int y, int width, int height, int colour)
    {
        graphics.fill(x, y, x + width - 1, y + height - 1, SLOT_SHADE);
        graphics.fill(x + 1, y + 1, x + width, y + height, BRIGHT);
        graphics.fill(x + 1, y + 1, x + width - 1, y + height - 1, colour);
    }

    private void drawResidents(GuiGraphics graphics, int x, int y)
    {
        List<AquariumNews.Resident> all = residents();
        for (int row = 0; row < ROWS && this.firstRow + row < all.size(); row++)
        {
            AquariumNews.Resident resident = all.get(this.firstRow + row);
            int at = y + row * ROW;
            if (resident.item().equals(this.chosen))
                graphics.fill(x + 1, at + 1, x + LIST_WIDTH - 1, at + ROW - 1, CHOSEN);
            ItemStack icon = icon(resident);
            graphics.renderItem(icon, x + 3, at + 1);
            graphics.renderItemDecorations(this.font, icon, x + 3, at + 1, resident.count() > 1 ? String.valueOf(resident.count()) : null);
        }
    }

    private static ItemStack icon(AquariumNews.Resident resident)
    {
        ResourceLocation id = ResourceLocation.tryParse(resident.item());
        return id == null ? ItemStack.EMPTY : new ItemStack(BuiltInRegistries.ITEM.get(id));
    }

    private void drawText(GuiGraphics graphics, int x, int y)
    {
        List<FormattedCharSequence> lines = lines();
        int shown = linesShown();
        this.firstLine = Mth.clamp(this.firstLine, 0, Math.max(0, lines.size() - shown));
        for (int i = 0; i < shown && this.firstLine + i < lines.size(); i++)
            graphics.drawString(this.font, lines.get(this.firstLine + i), x + MARGIN, y + MARGIN + i * LINE, BRIGHT, false);
        if (lines.size() <= shown)
            return;
        // A thin bar tells that there is more, and where in it one is.
        int height = LIST_HEIGHT - 2;
        int from = y + 1 + height * this.firstLine / lines.size();
        graphics.fill(x + TEXT_WIDTH - 3, from, x + TEXT_WIDTH - 1, from + height * shown / lines.size(), SLOT);
    }

    @Override
    protected void renderLabels(GuiGraphics graphics, int mouseX, int mouseY)
    {
        super.renderLabels(graphics, mouseX, mouseY);
        graphics.drawString(this.font, Component.translatable("container.waterwildlife.aquarium.food"), AquariumMenu.FOOD_X + 22, AquariumMenu.FOOD_Y + 4, LABEL, false);
        if (this.news != null)
            graphics.drawString(this.font, this.news.water(), WIDTH - LIST_X - this.font.width(this.news.water()), this.titleLabelY, LABEL, false);
    }

    @Override
    protected void renderTooltip(GuiGraphics graphics, int mouseX, int mouseY)
    {
        super.renderTooltip(graphics, mouseX, mouseY);
        int row = rowAt(mouseX, mouseY);
        if (row >= 0)
            graphics.renderTooltip(this.font, icon(residents().get(row)).getHoverName(), mouseX, mouseY);
        else if (this.hoveredSlot != null && this.hoveredSlot.index == 0 && !this.hoveredSlot.hasItem() && this.menu.getCarried().isEmpty())
            graphics.renderTooltip(this.font, this.font.split(Component.translatable("container.waterwildlife.aquarium.food.hint"), 180), mouseX, mouseY);
    }
}
