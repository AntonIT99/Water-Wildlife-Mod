package com.wolffsmod.waterwildlife.client.guide;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.SwimStyle;
import com.wolffsmod.waterwildlife.ecology.Climate;
import com.wolffsmod.waterwildlife.guide.Journal;
import com.wolffsmod.waterwildlife.item.FishStacks;
import com.wolffsmod.waterwildlife.registry.WildSpecies;
import org.jetbrains.annotations.Nullable;

import net.minecraft.ChatFormatting;
import net.minecraft.network.chat.Component;

import java.util.List;
import java.util.Locale;

/**
 * The two pages of a species: on the left the animal and what the player has had to do with it, on the
 * right the facts. They follow from its {@link FishBiology} and habitat, all but one short text. What is
 * only an estimate there, such as speeds and the size of shoals, is not told as a fact here.
 */
final class SpeciesPages
{
    private static final String KEY = "guide.waterwildlife.";
    private static final int PICTURE_HEIGHT = 48;

    private SpeciesPages()
    {}

    static void print(Print left, Print right, WildSpecies species, @Nullable Journal.Entry entry, Portrait portrait, float partialTick)
    {
        portrait.draw(left.graphics, left.x, left.y(), GuideScreen.PRINT_WIDTH, PICTURE_HEIGHT, partialTick);
        left.space(PICTURE_HEIGHT + 3);
        if (entry == null)
        {
            left.heading(Component.translatable(KEY + "unknown").withStyle(ChatFormatting.BOLD));
            left.space(4);
            left.text(Component.translatable(KEY + "how_to_watch"));
            printWaters(right, species);
            return;
        }
        printAnimal(left, species, entry);
        printFacts(right, species);
    }

    private static void printAnimal(Print page, WildSpecies species, Journal.Entry entry)
    {
        page.name(species.type().get().getDescription().copy().withStyle(ChatFormatting.BOLD));
        page.faded(Component.literal(species.biology().scientificName()).withStyle(ChatFormatting.ITALIC));
        page.space(3);
        page.text(Component.translatable(KEY + species.id()));
        if (!entry.isCaught())
            return;
        page.toFoot(2);
        page.heading(Component.translatable(KEY + "longest_catch", entry.day()));
        page.fact(FishStacks.size(species.biology(), entry.longest()));
    }

    private static void printWaters(Print page, WildSpecies species)
    {
        page.heading(Component.translatable(KEY + "lives_in"));
        page.fact(GuideScreen.waters(species));
        page.space(4);
    }

    private static void printFacts(Print page, WildSpecies species)
    {
        FishBiology biology = species.biology();
        printWaters(page, species);
        page.heading(Component.translatable(KEY + "climate"));
        page.fact(climate(Climate.of(species.habitat())));
        page.space(4);
        page.heading(Component.translatable(KEY + "size"));
        page.fact(Component.translatable(KEY + "size.common", FishStacks.size(biology, (int) Math.round(biology.typicalLength()))));
        page.fact(Component.translatable(KEY + "size.large", FishStacks.size(biology, (int) Math.round(biology.maxLength()))));
        page.space(4);
        page.heading(Component.translatable(KEY + "way_of_life"));
        page.fact(Component.translatable(KEY + "company." + company(biology)));
        page.fact(Component.translatable(KEY + "active." + name(biology.activity())));
        page.fact(Component.translatable(KEY + "level." + name(biology.swimLevel())));
        if (biology.hunting() != null)
            page.fact(Component.translatable(KEY + (biology.swimStyle() == SwimStyle.LURKING ? "hunts.lurking" : "hunts")));
    }

    private static Component climate(List<Climate> climates)
    {
        if (climates.isEmpty())
            return Component.empty();
        Component coldest = climateName(climates.get(0));
        return climates.size() == 1 ? coldest : Component.translatable(KEY + "climate.range", coldest, climateName(climates.get(climates.size() - 1)));
    }

    private static Component climateName(Climate climate)
    {
        return Component.translatable(KEY + "climate." + name(climate));
    }

    /** Every value of a fact has a text of its own, as TranslationTest checks. */
    private static String name(Enum<?> fact)
    {
        return fact.name().toLowerCase(Locale.ROOT);
    }

    private static String company(FishBiology biology)
    {
        if (biology.solitaryLength() <= biology.minLength())
            return "alone";
        if (biology.solitaryLength() != FishBiology.NEVER_SOLITARY)
            return "shoal_when_young";
        // A pair of angelfish or the few clownfish of one anemone are no shoal.
        if (biology.maxShoal() <= 2)
            return "pair";
        return biology.maxShoal() <= 5 ? "small_group" : "shoal";
    }
}
