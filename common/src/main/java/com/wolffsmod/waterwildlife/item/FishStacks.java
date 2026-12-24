package com.wolffsmod.waterwildlife.item;

import com.wolffsmod.waterwildlife.biology.ColourVariant;
import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.platform.StackData;
import com.wolffsmod.waterwildlife.registry.WildSpecies;
import com.wolffsmod.waterwildlife.registry.WildlifeItems;
import org.jetbrains.annotations.Nullable;

import net.minecraft.ChatFormatting;
import net.minecraft.network.chat.Component;
import net.minecraft.network.chat.MutableComponent;
import net.minecraft.world.item.ItemStack;

import java.util.List;
import java.util.Locale;

/** Dead fish as items. Each keeps the length it had, and the weight follows from that. */
public final class FishStacks
{
    /** Where a living fish in a bucket keeps its exact length. */
    public static final String BUCKET_LENGTH = "Length";
    private static final int GRAMS = 1000;
    /** From these weights on nobody misses the decimal, and the shorter text fits the lines of the guide. */
    private static final double WHOLE_GRAMS = 10.0;
    private static final double WHOLE_KILOGRAMS = 100.0;
    private static final double WHOLE_TONNES = 100.0;
    private static final double KILOGRAMS_PER_TONNE = 1000.0;

    private FishStacks()
    {}

    public static ItemStack of(WildSpecies species, double length, @Nullable ColourVariant variant)
    {
        ItemStack stack = new ItemStack(WildlifeItems.fish(species));
        describe(stack, length, variant);
        return stack;
    }

    /** One of the usual colour. */
    public static ItemStack of(WildSpecies species, double length)
    {
        return of(species, length, null);
    }

    /** Notes what the living one was like, in whole centimetres, so that fish of the same length stack. */
    public static void describe(ItemStack stack, double length, @Nullable ColourVariant variant)
    {
        StackData.setLength(stack, (int) Math.round(length));
        if (variant != null)
            StackData.setVariant(stack, variant.name());
    }

    /** A fish that came from a command has no length of its own and counts as a typical one. */
    public static double length(WildSpecies species, ItemStack stack)
    {
        int length = StackData.length(stack);
        return length > 0 ? length : species.biology().typicalLength();
    }

    public static void describe(WildSpecies species, ItemStack stack, List<Component> lines)
    {
        lines.add(scientificName(species.biology()));
        int length = StackData.length(stack);
        if (length > 0)
            lines.add(size(species.biology(), length).withStyle(ChatFormatting.GRAY));
    }

    public static void describeBucket(WildSpecies species, ItemStack stack, List<Component> lines)
    {
        lines.add(scientificName(species.biology()));
        double length = StackData.bucketData(stack).getDouble(BUCKET_LENGTH);
        if (length > 0.0)
            lines.add(size(species.biology(), (int) Math.round(length)).withStyle(ChatFormatting.GRAY));
    }

    /** Whether the fish, dead or in a bucket, was a male in colours of its own. One without a length counts as a female. */
    public static boolean isMale(WildSpecies species, ItemStack stack)
    {
        double length = knownLength(species, stack);
        return length > 0.0 && species.biology().isMale(length);
    }

    /** Whether it still had the colours of the young. One without a length counts as grown up. */
    public static boolean isYoung(WildSpecies species, ItemStack stack)
    {
        double length = knownLength(species, stack);
        return length > 0.0 && species.biology().isYoung(length);
    }

    /** The length of a fish, dead or in a bucket, or 0 if it has none. */
    private static double knownLength(WildSpecies species, ItemStack stack)
    {
        return stack.is(WildlifeItems.bucket(species)) ? StackData.bucketData(stack).getDouble(BUCKET_LENGTH) : StackData.length(stack);
    }

    /** The colour of the fish, dead or in a bucket, or null if it is the usual one. */
    @Nullable
    public static ColourVariant variant(WildSpecies species, ItemStack stack)
    {
        return species.biology().variant(stack.is(WildlifeItems.bucket(species)) ? StackData.bucketData(stack).getString(WildAnimal.VARIANT_TAG) : StackData.variant(stack));
    }

    private static Component scientificName(FishBiology biology)
    {
        return Component.literal(biology.scientificName()).withStyle(ChatFormatting.GRAY, ChatFormatting.ITALIC);
    }

    /** Length in cm and the weight that goes with it, or metres and tonnes for the heaviest. The decimal sign is part of the translation, because half of Europe writes a comma. */
    public static MutableComponent size(FishBiology biology, int length)
    {
        double kilograms = biology.massKilograms(length);
        double grams = kilograms * GRAMS;
        if (Math.round(kilograms) >= KILOGRAMS_PER_TONNE)
        {
            String[] metres = decimal(length / 100.0);
            double tonnes = kilograms / KILOGRAMS_PER_TONNE;
            if (tonnes >= WHOLE_TONNES)
                return Component.translatable("tooltip.waterwildlife.size_in_whole_tonnes", metres[0], metres[1], Math.round(tonnes));
            String[] parts = decimal(tonnes);
            return Component.translatable("tooltip.waterwildlife.size_in_tonnes", metres[0], metres[1], parts[0], parts[1]);
        }
        if (Math.round(grams) >= GRAMS)
            return weight("kilograms", length, kilograms, WHOLE_KILOGRAMS);
        return weight("grams", length, grams, WHOLE_GRAMS);
    }

    /** The whole number and its first decimal. */
    private static String[] decimal(double number)
    {
        return String.format(Locale.ROOT, "%.1f", number).split("\\.");
    }

    /** With one decimal below a certain weight, so that a tiny fish does not weigh nothing. */
    private static MutableComponent weight(String unit, int length, double weight, double wholeFrom)
    {
        String[] parts = decimal(weight);
        if (weight >= wholeFrom)
            return Component.translatable("tooltip.waterwildlife.size_in_whole_" + unit, length, Math.round(weight));
        return Component.translatable("tooltip.waterwildlife.size_in_" + unit, length, parts[0], parts[1]);
    }
}
