package com.wolffsmod.waterwildlife.client.guide;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.ecology.Realm;
import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.registry.WildSpecies;
import org.apache.commons.lang3.StringUtils;

import net.minecraft.client.Minecraft;
import net.minecraft.network.chat.Component;
import net.minecraft.network.chat.contents.TranslatableContents;

import java.util.Collection;
import java.util.List;
import java.util.Locale;

/**
 * The whole field guide as data for its browser version, which {@code tools/browser_guide.py} makes. It has nothing of its own:
 * the texts are those of {@link SpeciesPages}, not yet translated, and the rest is what {@link AnimalScreen} would show.
 */
public final class GuideExport
{
    private GuideExport()
    {}

    /** Needs an open world, for the animals to be shown have to be in one. */
    public static JsonObject of(Collection<WildSpecies> species)
    {
        Chapters<WildSpecies> chapters = new Chapters<>(species, 1, 1, one -> true);
        JsonObject guide = new JsonObject();
        guide.add("realms", names(chapters.realms().stream().map(GuideExport::name).toList()));
        // The pictures of the map are in the order of all of them.
        guide.add("map", names(List.of(Realm.values()).stream().map(GuideExport::name).toList()));
        JsonArray cell = new JsonArray();
        List.of(RangeMap.WIDTH, RangeMap.HEIGHT, RangeMap.COLUMNS).forEach(cell::add);
        guide.add("mapCell", cell);
        guide.add("seas", names(chapters.realms().stream().filter(Realm::isSea).map(GuideExport::name).toList()));
        JsonArray all = new JsonArray();
        chapters.species().forEach(one -> all.add(describe(one)));
        guide.add("species", all);
        return guide;
    }

    private static JsonObject describe(WildSpecies species)
    {
        JsonObject page = new JsonObject();
        page.addProperty("id", species.id());
        page.addProperty("latin", species.biology().scientificName());
        page.add("realms", names(List.of(Realm.values()).stream().filter(realm -> species.habitat().realms().isEmpty() || species.habitat().realms().contains(realm)).map(GuideExport::name).toList()));
        JsonArray sections = new JsonArray();
        for (SpeciesPages.Section section : List.of(SpeciesPages.size(species), SpeciesPages.waters(species), SpeciesPages.wayOfLife(species)))
        {
            JsonObject one = new JsonObject();
            one.add("heading", text(section.heading()));
            JsonArray facts = new JsonArray();
            section.facts().forEach(fact -> facts.add(text(fact)));
            one.add("facts", facts);
            sections.add(one);
        }
        page.add("sections", sections);

        AnimalScreen viewer = new AnimalScreen(null, species);
        page.add("movements", names(viewer.movements()));
        page.addProperty("movement", viewer.shownMovement());
        page.add("sceneries", names(viewer.sceneries().stream().map(Scenery::name).toList()));
        WildAnimal first = viewer.looks().get(0).animal();
        page.addProperty("facing", Portrait.facing(first));
        page.addProperty("tip", Portrait.tip(first));
        page.addProperty("mouth", first.openMouthAnimation() != null);
        page.addProperty("jelly", species.biology().body().isJelly());
        JsonArray looks = new JsonArray();
        viewer.looks().forEach(look -> looks.add(describe(look)));
        page.add("looks", looks);
        return page;
    }

    private static JsonObject describe(AnimalScreen.Look look)
    {
        WildAnimal animal = look.animal();
        JsonObject one = new JsonObject();
        one.addProperty("name", look.id());
        one.addProperty("texture", StringUtils.substringBetween(Minecraft.getInstance().getEntityRenderDispatcher().getRenderer(animal).getTextureLocation(animal).getPath(), "entity/", ".png"));
        one.addProperty("male", animal.isMale());
        one.addProperty("size", animal.sizeScale());
        Portrait.Extent extent = Portrait.extent(animal);
        one.addProperty("width", extent.width());
        one.addProperty("height", extent.height());
        one.addProperty("ahead", extent.ahead());
        one.addProperty("up", extent.up());
        return one;
    }

    private static JsonArray names(Collection<String> names)
    {
        JsonArray array = new JsonArray();
        names.forEach(array::add);
        return array;
    }

    private static String name(Realm realm)
    {
        return realm.name().toLowerCase(Locale.ROOT);
    }

    /** As an array: the key of a text and what it is filled in with. A list of texts begins with an empty key, and plain words stay what they are. */
    private static JsonArray text(Component text)
    {
        JsonArray array = new JsonArray();
        if (text.getContents() instanceof TranslatableContents translated)
        {
            if (!text.getSiblings().isEmpty())
                throw new IllegalArgumentException(WaterWildlife.MOD_ID + ": a translated text with more behind it, which the browser version does not know: " + text.getString());
            array.add(translated.getKey());
            for (Object argument : translated.getArgs())
            {
                if (argument instanceof Component more)
                    array.add(text(more));
                else
                    array.add(String.valueOf(argument));
            }
            return array;
        }
        array.add("");
        String words = text.plainCopy().getString();
        if (!words.isEmpty())
            array.add(words);
        text.getSiblings().forEach(sibling -> array.add(text(sibling)));
        return array;
    }
}
