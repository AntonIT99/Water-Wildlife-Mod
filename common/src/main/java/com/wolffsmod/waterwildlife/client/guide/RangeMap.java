package com.wolffsmod.waterwildlife.client.guide;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.ecology.Realm;
import com.wolffsmod.waterwildlife.registry.WildSpecies;
import org.apache.commons.lang3.StringUtils;

import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.network.chat.Component;
import net.minecraft.network.chat.ComponentUtils;
import net.minecraft.resources.ResourceLocation;

import java.util.Arrays;
import java.util.Collection;
import java.util.List;
import java.util.Locale;

/** The world with the realms of a species in colour. {@code tools/world_map.py} draws the pictures. */
final class RangeMap
{
    static final int WIDTH = 122;
    static final int HEIGHT = 42;
    private static final ResourceLocation PICTURES = WaterWildlife.id("textures/gui/world_map.png");
    private static final int TEXTURE_WIDTH = 256;
    private static final int TEXTURE_HEIGHT = 512;
    private static final int COLUMNS = 2;

    private RangeMap()
    {}

    static void draw(GuiGraphics graphics, int x, int y, WildSpecies species)
    {
        draw(graphics, x, y, realms(species));
    }

    static void draw(GuiGraphics graphics, int x, int y, Collection<Realm> realms)
    {
        drawPicture(graphics, x, y, 0);
        for (Realm realm : realms)
            drawPicture(graphics, x, y, 1 + realm.ordinal());
    }

    private static void drawPicture(GuiGraphics graphics, int x, int y, int number)
    {
        graphics.blit(PICTURES, x, y, (float) (number % COLUMNS * WIDTH), (float) (number / COLUMNS * HEIGHT), WIDTH, HEIGHT, TEXTURE_WIDTH, TEXTURE_HEIGHT);
    }

    /** The same in words. */
    static Component names(WildSpecies species)
    {
        return Component.translatable("guide.waterwildlife.native_to", ComponentUtils.formatList(realms(species), Component.literal(", "), RangeMap::name));
    }

    private static Component name(Realm realm)
    {
        return Component.translatable("guide.waterwildlife.realm." + realm.name().toLowerCase(Locale.ROOT));
    }

    /** With a capital letter, which the name of a sea has only at the beginning of a line. */
    static Component title(Realm realm)
    {
        return Component.literal(StringUtils.capitalize(name(realm).getString()));
    }

    /** In the order of the enum, for a set has none of its own. One without realms is at home everywhere. */
    private static List<Realm> realms(WildSpecies species)
    {
        return Arrays.stream(Realm.values()).filter(realm -> species.habitat().realms().isEmpty() || species.habitat().realms().contains(realm)).toList();
    }
}
