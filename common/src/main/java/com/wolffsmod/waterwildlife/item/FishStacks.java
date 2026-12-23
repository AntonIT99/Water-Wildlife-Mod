package com.wolffsmod.waterwildlife.item;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.platform.StackData;
import com.wolffsmod.waterwildlife.registry.WildSpecies;
import com.wolffsmod.waterwildlife.registry.WildlifeItems;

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

    private FishStacks()
    {}

    /** In whole centimetres, so that fish of the same length stack. */
    public static ItemStack of(WildSpecies species, double length)
    {
        ItemStack stack = new ItemStack(WildlifeItems.fish(species));
        StackData.setLength(stack, (int) Math.round(length));
        return stack;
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
        double length = stack.is(WildlifeItems.bucket(species)) ? StackData.bucketData(stack).getDouble(BUCKET_LENGTH) : StackData.length(stack);
        return length > 0.0 && species.biology().isMale(length);
    }

    private static Component scientificName(FishBiology biology)
    {
        return Component.literal(biology.scientificName()).withStyle(ChatFormatting.GRAY, ChatFormatting.ITALIC);
    }

    /** Length in cm and the weight that goes with it. The decimal sign is part of the translation, because half of Europe writes a comma. */
    public static MutableComponent size(FishBiology biology, int length)
    {
        double kilograms = biology.massKilograms(length);
        double grams = kilograms * GRAMS;
        if (Math.round(grams) >= GRAMS)
            return weight("kilograms", length, kilograms, WHOLE_KILOGRAMS);
        return weight("grams", length, grams, WHOLE_GRAMS);
    }

    /** With one decimal below a certain weight, so that a tiny fish does not weigh nothing. */
    private static MutableComponent weight(String unit, int length, double weight, double wholeFrom)
    {
        String[] parts = String.format(Locale.ROOT, "%.1f", weight).split("\\.");
        if (weight >= wholeFrom)
            return Component.translatable("tooltip.waterwildlife.size_in_whole_" + unit, length, Math.round(weight));
        return Component.translatable("tooltip.waterwildlife.size_in_" + unit, length, parts[0], parts[1]);
    }
}
