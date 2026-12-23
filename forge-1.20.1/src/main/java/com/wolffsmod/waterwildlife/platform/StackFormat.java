package com.wolffsmod.waterwildlife.platform;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.world.item.ItemStack;

/** Writes items and reads them again. The later version needs the registries for that. */
public final class StackFormat
{
    StackFormat()
    {}

    public CompoundTag write(ItemStack stack)
    {
        return stack.isEmpty() ? new CompoundTag() : stack.save(new CompoundTag());
    }

    public ItemStack read(CompoundTag tag)
    {
        return ItemStack.of(tag);
    }
}
