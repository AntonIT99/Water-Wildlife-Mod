package com.wolffsmod.waterwildlife.client.guide;

import com.wolffsmod.waterwildlife.biology.Ashore;
import com.wolffsmod.waterwildlife.biology.Breeding;
import com.wolffsmod.waterwildlife.biology.Broods;
import com.wolffsmod.waterwildlife.biology.FieldNotes;
import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Food;
import com.wolffsmod.waterwildlife.biology.SwimStyle;
import com.wolffsmod.waterwildlife.ecology.Climate;
import com.wolffsmod.waterwildlife.ecology.Guild;
import com.wolffsmod.waterwildlife.ecology.Run;
import com.wolffsmod.waterwildlife.ecology.WaterEvent;
import com.wolffsmod.waterwildlife.guide.Journal;
import com.wolffsmod.waterwildlife.item.FishStacks;
import com.wolffsmod.waterwildlife.registry.WildSpecies;
import org.jetbrains.annotations.Nullable;

import net.minecraft.ChatFormatting;
import net.minecraft.network.chat.Component;
import net.minecraft.network.chat.ComponentUtils;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * The two pages of a species: on the left the animal, its size and what the player has had to do with it, on
 * the right the facts, above a map of where it is native. They follow from its {@link FishBiology}, habitat and {@link FieldNotes}, all but one short
 * text. What is only an estimate there, such as speeds and the size of shoals, is not told as a fact here.
 */
final class SpeciesPages
{
    private static final String KEY = "guide.waterwildlife.";
    static final int PICTURE_HEIGHT = 48;

    private SpeciesPages()
    {}

    static void print(Print left, Print right, WildSpecies species, @Nullable Journal.Entry entry, Portrait portrait, float partialTick)
    {
        portrait.draw(left.graphics, left.x, left.y(), GuideScreen.PRINT_WIDTH, PICTURE_HEIGHT, partialTick);
        left.space(PICTURE_HEIGHT + 3);
        // Also of one not seen yet, for the chapter it stands in tells as much.
        RangeMap.draw(right.graphics, right.x, right.foot() - RangeMap.HEIGHT, species);
        if (entry == null)
        {
            left.heading(Component.translatable(KEY + "unknown").withStyle(ChatFormatting.BOLD));
            left.space(4);
            left.text(Component.translatable(KEY + "how_to_watch"));
            printWaters(right, species);
            return;
        }
        printAnimal(left, species, entry);
        right.fit(right.foot() - RangeMap.HEIGHT, page -> printFacts(page, species));
    }

    private static void printAnimal(Print page, WildSpecies species, Journal.Entry entry)
    {
        page.name(species.type().get().getDescription().copy().withStyle(ChatFormatting.BOLD));
        page.faded(Component.literal(species.biology().scientificName()).withStyle(ChatFormatting.ITALIC));
        page.space(3);
        page.text(Component.translatable(KEY + species.id()));
        Section size = size(species);
        // As low as it goes, so that a long name and text have room above. The size of a giant can take two lines.
        page.toFoot((entry.isCaught() ? 3 : 1) + size.facts().stream().mapToInt(page::lines).sum());
        print(page, size);
        if (!entry.isCaught())
            return;
        page.heading(Component.translatable(KEY + "longest_catch", entry.day()));
        page.fact(FishStacks.size(species.biology(), entry.longest()));
    }

    private static void printWaters(Print page, WildSpecies species)
    {
        page.heading(Component.translatable(KEY + "lives_in"));
        page.fact(GuideScreen.waters(species));
    }

    private static void printFacts(Print page, WildSpecies species)
    {
        print(page, waters(species));
        page.space(4);
        print(page, wayOfLife(species));
    }

    private static void print(Print page, Section section)
    {
        page.heading(section.heading());
        section.facts().forEach(page::fact);
    }

    // ---- what the pages tell, which the browser version has from here too

    /** A heading and the facts below it. */
    record Section(Component heading, List<Component> facts)
    {}

    static Section size(WildSpecies species)
    {
        FishBiology biology = species.biology();
        return new Section(Component.translatable(KEY + size(biology)), List.of(Component.translatable(KEY + "size.common", FishStacks.size(biology, (int) Math.round(biology.typicalLength()))),
            Component.translatable(KEY + "size.large", FishStacks.size(biology, (int) Math.round(biology.maxLength())))));
    }

    static Section waters(WildSpecies species)
    {
        FieldNotes notes = species.notes();
        List<Component> facts = new ArrayList<>(List.of(GuideScreen.waters(species)));
        if (notes.isDepthKnown())
            facts.add(notes.shallowest() == 0 ? Component.translatable(KEY + "depth.down_to", notes.deepest()) : Component.translatable(KEY + "depth.range", notes.shallowest(), notes.deepest()));
        facts.add(Component.translatable(KEY + "climate", climate(Climate.of(species.habitat()))));
        return new Section(Component.translatable(KEY + "lives_in"), facts);
    }

    static Section wayOfLife(WildSpecies species)
    {
        FishBiology biology = species.biology();
        FieldNotes notes = species.notes();
        List<Component> facts = new ArrayList<>();
        facts.add(Component.translatable(KEY + "company." + company(biology)));
        facts.add(Component.translatable(KEY + "active." + name(biology.activity())));
        facts.add(Component.translatable(KEY + "level." + level(species)));
        if (biology.ashore() != Ashore.NEVER)
            facts.add(Component.translatable(KEY + "ashore." + name(biology.ashore())));
        if (biology.tentacles() != null)
            facts.add(Component.translatable(KEY + "sting." + name(biology.tentacles().sting())));
        // Where fish are but a part of the food, their name among the rest tells enough.
        if (species.huntsFish() && notes.food().indexOf(Food.FISH) <= 0)
            facts.add(Component.translatable(KEY + (biology.swimStyle().liesInWait() ? "hunts.lurking" : "hunts")));
        // Of some rare species, nobody has found out yet.
        if (!notes.food().isEmpty())
            facts.add(Component.translatable(KEY + "eats", food(notes)));
        if (species.habitat().run() != Run.NONE)
            facts.add(Component.translatable(KEY + "run." + name(species.habitat().run())));
        Breeding breeding = Broods.of(species.id());
        if (breeding.isPlacePublished())
            facts.add(Component.translatable(KEY + "spawns." + name(breeding.place())));
        for (WaterEvent event : WaterEvent.values())
        {
            boolean hunts = event == WaterEvent.BAIT_BALL && species.habitat().guild() != Guild.SMALL_FISH;
            if (species.habitat().events().contains(event))
                facts.add(Component.translatable(KEY + "event." + event.id() + (hunts ? ".hunter" : "")));
        }
        return new Section(Component.translatable(KEY + "way_of_life"), facts);
    }

    private static Component food(FieldNotes notes)
    {
        return ComponentUtils.formatList(notes.food(), Component.literal(", "), food -> Component.translatable(KEY + "food." + name(food)));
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

    /** What is measured. */
    private static String size(FishBiology biology)
    {
        return switch (biology.body())
        {
            case CRAB, SWIMMING_CRAB -> "size.shell_width";
            case TURTLE -> "size.shell_length";
            case RAY -> "size.disc";
            case CUTTLEFISH, SQUID -> "size.mantle";
            case NAUTILUS, ARGONAUT -> "size.shell";
            case SEA_SNAIL -> "size.snail_shell";
            case STARFISH -> "size.span";
            case SEA_SPIDER -> "size.leg_span";
            case URCHIN -> "size.without_spines";
            case HERMIT_CRAB -> "size.carapace";
            case JELLYFISH -> biology.swimStyle() == SwimStyle.FLOATING ? "size.float" : "size.bell";
            default -> "size";
        };
    }

    private static String level(WildSpecies species)
    {
        FishBiology biology = species.biology();
        return switch (biology.swimStyle())
        {
            case RESTING -> "on_bottom";
            case CRAWLING -> "crawling";
            case BURROWING -> "burrowing";
            // Only crabs of the shore leave the water.
            case WALKING -> species.goesAshore() ? "walking" : "crawling";
            case FLOATING -> "floating";
            case HOLDING -> "holding";
            default -> name(biology.swimLevel());
        };
    }

    private static String company(FishBiology biology)
    {
        if (biology.solitaryLength() <= biology.minLength())
            return "alone";
        if (biology.solitaryLength() != FishBiology.NEVER_SOLITARY)
            return "shoal_when_young";
        if (biology.swimStyle() == SwimStyle.BURROWING)
            return "colony";
        if (biology.body().drifts())
            return "swarm";
        // A pair of angelfish or the few clownfish of one anemone are no shoal.
        if (biology.maxShoal() <= 2)
            return "pair";
        return biology.maxShoal() <= 5 ? "small_group" : "shoal";
    }
}
