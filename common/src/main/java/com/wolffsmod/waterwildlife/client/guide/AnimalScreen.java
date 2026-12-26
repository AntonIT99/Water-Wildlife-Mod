package com.wolffsmod.waterwildlife.client.guide;

import com.mojang.blaze3d.platform.InputConstants;
import com.mojang.blaze3d.systems.RenderSystem;
import com.wolffsmod.waterwildlife.biology.ColourVariant;
import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.client.WildFishRenderer;
import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.entity.WildJellyfish;
import com.wolffsmod.waterwildlife.platform.Backdrop;
import com.wolffsmod.waterwildlife.platform.PagedScreen;
import com.wolffsmod.waterwildlife.registry.WildSpecies;
import org.jetbrains.annotations.Nullable;
import org.lwjgl.glfw.GLFW;
import org.lwjgl.opengl.GL11;

import net.minecraft.ChatFormatting;
import net.minecraft.Util;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.Renderable;
import net.minecraft.client.gui.components.Tooltip;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.network.chat.CommonComponents;
import net.minecraft.network.chat.Component;
import net.minecraft.util.Mth;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;

/** One animal of the field guide at close range, before the waters it comes from: to be turned, enlarged and watched in each of its movements. */
final class AnimalScreen extends PagedScreen
{
    private static final String KEY = "guide.waterwildlife.viewer.";
    /** Every movement a species can have, in the order in which they are offered. The mouth opens on top of any of them. */
    static final List<String> MOVEMENTS = List.of("swim", "side", "idle", "rest", "walk", "walk_left", "walk_right", "crawl", "climb", "dart", "jet", "hold", "threat", "curl", "puffed", "burrow",
        "hide", "buried", "flop");

    private static final int MARGIN = 6;
    private static final int GAP = 4;
    private static final int BUTTON_HEIGHT = 20;
    private static final int MOST_WIDTH = 140;
    private static final int SMALL_WIDTH = 60;
    private static final int TITLE_HEIGHT = 40;
    private static final int CONTROLS_HEIGHT = 54;
    private static final int SHADE = 0x90000000;

    /** So far in front that no part of an enlarged animal ends up behind the picture or before the eye. */
    private static final double DEPTH = 4000.0;
    private static final double LEAST_ZOOM = 0.4;
    private static final double MOST_ZOOM = 8.0;
    private static final double ZOOM_PER_NOTCH = 1.15;
    /** A little ahead of side on, so that the body has a shape from the start. */
    private static final float ASLANT = 20.0F;
    private static final float DEGREES_PER_PIXEL = 0.8F;
    private static final float DEGREES_PER_KEY = 10.0F;
    private static final float DEGREES_PER_SECOND = 30.0F;
    private static final float STEEPEST = 90.0F;
    /** What a new movement needs to blend in and a mouth to open, if the animal stands still otherwise. */
    private static final int SETTLING_TICKS = 6;

    private final Screen book;
    private final WildSpecies species;
    private final List<Look> looks = new ArrayList<>();
    private final List<String> movements;
    private final List<Scenery> sceneries;
    private int look;
    private int movement;
    /** One past the last is none, which leaves the view of the world. */
    private int scenery;
    private boolean animated = true;
    private boolean turning;
    private boolean mouthOpen;
    private int settling;

    private float yaw;
    private float tip;
    private double zoom;
    private double across;
    private double down;
    private boolean held;
    private long drawn;

    /** One of the appearances of a species. */
    record Look(String id, WildAnimal animal)
    {
        private Component name()
        {
            return Component.translatable(KEY + this.id);
        }
    }

    AnimalScreen(Screen book, WildSpecies species)
    {
        super(species.type().get().getDescription());
        this.book = book;
        this.species = species;
        FishBiology biology = species.biology();
        if (biology.hasMaleColours())
        {
            addLook("female", biology.femaleExample());
            addLook("male", biology.maleExample());
        }
        else
        {
            addLook("adult", biology.typicalLength());
        }
        for (ColourVariant variant : biology.variants())
            addLook("rare", biology.typicalLength()).setVariant(variant);
        if (biology.hasYoungColours())
            addLook("young", biology.youngExample());

        WildAnimal first = this.looks.get(0).animal();
        Set<String> known = ((WildFishRenderer<?>) Minecraft.getInstance().getEntityRenderDispatcher().getRenderer(first)).movements();
        this.movements = MOVEMENTS.stream().filter(known::contains).toList();
        // As in the book, but there a jellyfish has drawn in its tentacles to fit onto the page.
        String usual = first instanceof WildJellyfish ? "idle" : first.currentAnimation().substring(first.currentAnimation().lastIndexOf('.') + 1);
        this.movement = Math.max(0, this.movements.indexOf(usual));
        this.sceneries = Scenery.of(species.habitat());
        showMovement();
        resetView();
    }

    private WildAnimal addLook(String name, double length)
    {
        WildAnimal animal = Portrait.create(this.species, Minecraft.getInstance().level, length);
        this.looks.add(new Look(name, animal));
        return animal;
    }

    List<Look> looks()
    {
        return this.looks;
    }

    List<String> movements()
    {
        return this.movements;
    }

    /** What it does until the reader chooses something else, or null if it cannot move. */
    @Nullable
    String shownMovement()
    {
        return this.movements.isEmpty() ? null : this.movements.get(this.movement);
    }

    List<Scenery> sceneries()
    {
        return this.sceneries;
    }

    private WildAnimal animal()
    {
        return this.looks.get(this.look).animal();
    }

    private void showMovement()
    {
        // Files of a resource pack may lack all of them.
        if (!this.movements.isEmpty())
            this.looks.forEach(one -> one.animal().showMovement(this.movements.get(this.movement)));
        this.settling = SETTLING_TICKS;
    }

    private void openMouth(boolean open)
    {
        this.mouthOpen = open;
        this.looks.forEach(one -> one.animal().setMouthOpen(open));
        this.settling = SETTLING_TICKS;
    }

    private void resetView()
    {
        this.yaw = Portrait.facing(animal()) + ASLANT;
        this.tip = Portrait.tip(animal());
        this.zoom = 1.0;
        this.across = 0.0;
        this.down = 0.0;
    }

    // ---- controls

    @Override
    protected void init()
    {
        int width = Math.min(MOST_WIDTH, (this.width - 2 * MARGIN - 2 * GAP) / 3);
        int left = (this.width - 3 * width - 2 * GAP) / 2;
        int top = this.height - CONTROLS_HEIGHT + MARGIN;
        addChoice(left, top, width, "movement", this.movements.stream().<Component>map(one -> Component.translatable(KEY + "movement." + one)).toList(), this.movement, next ->
        {
            this.movement = next;
            showMovement();
        });
        addChoice(left + width + GAP, top, width, "look", this.looks.stream().map(Look::name).toList(), this.look, next -> this.look = next);
        List<Component> places = new ArrayList<>(this.sceneries.stream().map(Scenery::title).toList());
        places.add(Component.translatable(KEY + "scenery.none"));
        addChoice(left + 2 * (width + GAP), top, width, "scenery", places, this.scenery, next -> this.scenery = next);

        int row = top + BUTTON_HEIGHT + GAP;
        int x = left;
        x = addCheck(x, row, "animation", this.animated, checked -> this.animated = checked);
        x = addCheck(x, row, "turning", this.turning, checked -> this.turning = checked);
        if (animal().openMouthAnimation() != null)
            addCheck(x, row, "mouth", this.mouthOpen, this::openMouth);
        addRenderableWidget(Button.builder(CommonComponents.GUI_DONE, button -> onClose()).bounds(left + 3 * width + 2 * GAP - SMALL_WIDTH, row, SMALL_WIDTH, BUTTON_HEIGHT).build());
        addRenderableWidget(Button.builder(Component.translatable(KEY + "reset"), button -> resetView()).bounds(this.width - MARGIN - SMALL_WIDTH, MARGIN, SMALL_WIDTH, BUTTON_HEIGHT).build());
    }

    @FunctionalInterface
    private interface Chosen
    {
        void number(int next);
    }

    /** A button that goes on to the next choice with each click, or back with Shift. */
    private void addChoice(int x, int y, int width, String name, List<Component> choices, int chosen, Chosen action)
    {
        Component text = choices.isEmpty() ? Component.empty() : choices.get(chosen);
        // Not found by its text, for two rare colours have the same.
        int[] current = {chosen};
        Button button = Button.builder(text, pressed ->
        {
            current[0] = Math.floorMod(current[0] + (hasShiftDown() ? -1 : 1), choices.size());
            pressed.setMessage(choices.get(current[0]));
            action.number(current[0]);
        }).bounds(x, y, width, BUTTON_HEIGHT).tooltip(Tooltip.create(Component.translatable(KEY + name))).build();
        button.active = choices.size() > 1;
        addRenderableWidget(button);
    }

    /** Returns where the next one begins. */
    private int addCheck(int x, int y, String name, boolean checked, CheckField.Changed changed)
    {
        CheckField field = addRenderableWidget(new CheckField(x, y + (BUTTON_HEIGHT - CheckField.HEIGHT) / 2, Component.translatable(KEY + name), checked, changed));
        return x + field.getWidth() + 2 * GAP;
    }

    @Override
    public void scrolled(double amount)
    {
        this.zoom = Mth.clamp(this.zoom * Math.pow(ZOOM_PER_NOTCH, amount), LEAST_ZOOM, MOST_ZOOM);
    }

    @Override
    public boolean mouseClicked(double x, double y, int button)
    {
        if (super.mouseClicked(x, y, button))
            return true;
        this.held = true;
        return true;
    }

    @Override
    public boolean mouseReleased(double x, double y, int button)
    {
        this.held = false;
        return super.mouseReleased(x, y, button);
    }

    /** The left button turns the animal, any other one moves it. */
    @Override
    public boolean mouseDragged(double x, double y, int button, double right, double downwards)
    {
        if (super.mouseDragged(x, y, button, right, downwards))
            return true;
        if (!this.held)
            return false;
        if (button == InputConstants.MOUSE_BUTTON_LEFT)
        {
            turn((float) right * DEGREES_PER_PIXEL, (float) downwards * DEGREES_PER_PIXEL);
        }
        else
        {
            this.across = Mth.clamp(this.across + right, -this.width, this.width);
            this.down = Mth.clamp(this.down + downwards, -this.height, this.height);
        }
        return true;
    }

    private void turn(float right, float downwards)
    {
        this.yaw = Mth.wrapDegrees(this.yaw - right);
        this.tip = Mth.clamp(this.tip + downwards, -STEEPEST, STEEPEST);
    }

    @Override
    public boolean keyPressed(int key, int scanCode, int modifiers)
    {
        switch (key)
        {
            case InputConstants.KEY_LEFT -> turn(-DEGREES_PER_KEY, 0.0F);
            case InputConstants.KEY_RIGHT -> turn(DEGREES_PER_KEY, 0.0F);
            case InputConstants.KEY_UP -> turn(0.0F, -DEGREES_PER_KEY);
            case InputConstants.KEY_DOWN -> turn(0.0F, DEGREES_PER_KEY);
            case InputConstants.KEY_PAGEUP, GLFW.GLFW_KEY_KP_ADD -> scrolled(1.0);
            case InputConstants.KEY_PAGEDOWN, GLFW.GLFW_KEY_KP_SUBTRACT -> scrolled(-1.0);
            default -> {
                return super.keyPressed(key, scanCode, modifiers);
            }
        }
        return true;
    }

    @Override
    public void tick()
    {
        if (!isMoving())
            return;
        this.looks.forEach(one -> one.animal().tickCount++);
        this.settling = Math.max(0, this.settling - 1);
    }

    /** Whoever stops it lets it finish the tick, or it would jump back to the beginning of that. */
    private boolean isMoving()
    {
        return this.animated || this.settling > 0;
    }

    @Override
    public void onClose()
    {
        this.minecraft.setScreen(this.book);
    }

    @Override
    public boolean isPauseScreen()
    {
        return false;
    }

    // ---- drawing

    @Override
    public void render(GuiGraphics graphics, int mouseX, int mouseY, float partialTick)
    {
        if (this.scenery < this.sceneries.size())
            this.sceneries.get(this.scenery).draw(graphics, this.width, this.height);
        else
            Backdrop.draw(this, graphics, mouseX, mouseY, partialTick);

        long now = Util.getMillis();
        if (this.turning && !this.held && this.drawn != 0L)
            this.yaw = Mth.wrapDegrees(this.yaw + (now - this.drawn) * DEGREES_PER_SECOND / 1000.0F);
        this.drawn = now;

        int room = this.height - TITLE_HEIGHT - CONTROLS_HEIGHT;
        double scale = Portrait.scale(animal(), this.width - 2.0 * MARGIN, room) * this.zoom;
        Portrait.draw(graphics, animal(), this.width / 2.0 + this.across, TITLE_HEIGHT + room / 2.0 + this.down, DEPTH, scale, this.yaw, this.tip, isMoving() ? partialTick : 0.0F);
        // All else is drawn over the animal, however large it is.
        RenderSystem.clear(GL11.GL_DEPTH_BUFFER_BIT, Minecraft.ON_OSX);

        graphics.fill(0, 0, this.width, TITLE_HEIGHT - GAP, SHADE);
        graphics.fill(0, this.height - CONTROLS_HEIGHT, this.width, this.height, SHADE);
        int middle = this.width / 2;
        graphics.drawCenteredString(this.font, this.title, middle, MARGIN, 0xFFFFFF);
        graphics.drawCenteredString(this.font, Component.literal(this.species.biology().scientificName()).withStyle(ChatFormatting.ITALIC), middle, MARGIN + 10, 0xC0C0C0);
        graphics.drawCenteredString(this.font, Component.translatable(KEY + "hint"), middle, MARGIN + 20, 0xA0A0A0);
        for (Renderable widget : this.renderables)
            widget.render(graphics, mouseX, mouseY, partialTick);
    }
}
