package com.wolffsmod.waterwildlife.platform;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.world.item.BlockItem;
import net.minecraft.world.item.ItemStack;

import java.util.function.Consumer;

/** What an item remembers beyond its kind. The later version keeps it in components, the earlier one in NBT. */
public final class StackData
{
    private static final String LENGTH = "FishLength";
    private static final String VARIANT = "FishVariant";
    private static final String AIR = "Air";

    private StackData()
    {}

    /** Length of a fish in cm, or 0 if it has none. */
    public static int length(ItemStack stack)
    {
        CompoundTag tag = stack.getTag();
        return tag == null ? 0 : tag.getInt(LENGTH);
    }

    public static void setLength(ItemStack stack, int length)
    {
        stack.getOrCreateTag().putInt(LENGTH, length);
    }

    /** What the item of a block knows about what is in it. Changing the result changes nothing. */
    public static CompoundTag blockData(ItemStack stack)
    {
        CompoundTag tag = BlockItem.getBlockEntityData(stack);
        return tag == null ? new CompoundTag() : tag.copy();
    }

    /** The name of its colour, or an empty one if it has the usual one. */
    public static String variant(ItemStack stack)
    {
        CompoundTag tag = stack.getTag();
        return tag == null ? "" : tag.getString(VARIANT);
    }

    public static void setVariant(ItemStack stack, String variant)
    {
        stack.getOrCreateTag().putString(VARIANT, variant);
    }

    /** What is left in a diving tank, or 0 if it was never filled. */
    public static int air(ItemStack stack)
    {
        CompoundTag tag = stack.getTag();
        return tag == null ? 0 : tag.getInt(AIR);
    }

    public static void setAir(ItemStack stack, int air)
    {
        stack.getOrCreateTag().putInt(AIR, air);
    }

    /** What a bucket knows about the animal in it. Changing the result changes nothing. */
    public static CompoundTag bucketData(ItemStack stack)
    {
        CompoundTag tag = stack.getTag();
        return tag == null ? new CompoundTag() : tag.copy();
    }

    public static void updateBucketData(ItemStack stack, Consumer<CompoundTag> change)
    {
        change.accept(stack.getOrCreateTag());
    }
}
