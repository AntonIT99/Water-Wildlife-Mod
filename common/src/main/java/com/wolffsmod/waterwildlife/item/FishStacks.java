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

    private static Component scientificName(FishBiology biology)
    {
        return Component.literal(biology.scientificName()).withStyle(ChatFormatting.GRAY, ChatFormatting.ITALIC);
    }

    /** Length in cm and the weight that goes with it. The decimal sign is part of the translation, because half of Europe writes a comma. */
    public static MutableComponent size(FishBiology biology, int length)
    {
        long grams = Math.round(biology.massKilograms(length) * GRAMS);
        if (grams < GRAMS)
            return Component.translatable("tooltip.waterwildlife.size_in_grams", length, grams);
        String[] kilograms = String.format(Locale.ROOT, "%.1f", grams / (double) GRAMS).split("\\.");
        return Component.translatable("tooltip.waterwildlife.size_in_kilograms", length, kilograms[0], kilograms[1]);
    }
}
