package com.wolffsmod.waterwildlife.client.guide;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.ecology.Habitat;
import com.wolffsmod.waterwildlife.ecology.Realm;
import com.wolffsmod.waterwildlife.ecology.WaterKind;
import org.apache.commons.lang3.StringUtils;

import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.network.chat.Component;
import net.minecraft.resources.ResourceLocation;

import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;

/**
 * A picture of the waters an animal comes from, to stand behind it. Each region has one. The deep sea and caves, which
 * look alike everywhere, have one for all of them.
 */
record Scenery(String name, Component title)
{
    static final int WIDTH = 640;
    static final int HEIGHT = 360;

    /** Those that a species is at home in, the most fitting first. */
    static List<Scenery> of(Habitat habitat)
    {
        WaterKind usual = Arrays.stream(WaterKind.values()).max(Comparator.comparingDouble(habitat::abundanceIn)).orElseThrow();
        if (usual == WaterKind.DEEP_SEA || usual == WaterKind.CAVE)
            return List.of(new Scenery(usual.id(), Component.literal(StringUtils.capitalize(Component.translatable("guide.waterwildlife.water." + usual.id()).getString()))));
        // One that wanders between river and sea has regions of both.
        return Arrays.stream(Realm.values()).filter(realm -> habitat.realms().isEmpty() || habitat.realms().contains(realm)).sorted(Comparator.comparing(realm -> realm.isSea() != usual.isSalt()))
            .map(realm -> new Scenery(realm.name().toLowerCase(Locale.ROOT), RangeMap.title(realm))).toList();
    }

    private ResourceLocation file()
    {
        return WaterWildlife.id("textures/gui/scenery/" + this.name + ".png");
    }

    /** Covers a whole screen, cut off where the shape differs. */
    void draw(GuiGraphics graphics, int width, int height)
    {
        double scale = Math.max((double) width / WIDTH, (double) height / HEIGHT);
        int shownWidth = (int) Math.round(width / scale);
        int shownHeight = (int) Math.round(height / scale);
        graphics.blit(file(), 0, 0, width, height, (WIDTH - shownWidth) / 2.0F, (HEIGHT - shownHeight) / 2.0F, shownWidth, shownHeight, WIDTH, HEIGHT);
    }
}
