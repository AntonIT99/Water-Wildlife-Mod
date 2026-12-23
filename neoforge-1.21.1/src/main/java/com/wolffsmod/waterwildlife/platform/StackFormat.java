package com.wolffsmod.waterwildlife.platform;

import net.minecraft.core.HolderLookup;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.world.item.ItemStack;

/** Writes items and reads them again. The later version needs the registries for that. */
public final class StackFormat
{
    private final HolderLookup.Provider registries;

    StackFormat(HolderLookup.Provider registries)
    {
        this.registries = registries;
    }

    public CompoundTag write(ItemStack stack)
    {
        return stack.isEmpty() ? new CompoundTag() : (CompoundTag) stack.save(this.registries);
    }

    public ItemStack read(CompoundTag tag)
    {
        return ItemStack.parseOptional(this.registries, tag);
    }
}
