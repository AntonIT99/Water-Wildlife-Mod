package com.wolffsmod.waterwildlife.platform;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.world.item.ItemStack;

import java.util.function.Consumer;

/** What an item remembers beyond its kind. The later version keeps it in components, the earlier one in NBT. */
public final class StackData
{
    private static final String LENGTH = "FishLength";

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
