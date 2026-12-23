package com.wolffsmod.waterwildlife.platform;

import net.minecraft.core.HolderLookup;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.saveddata.SavedData;

import java.util.function.Function;
import java.util.function.Supplier;

/** Something a dimension remembers in a file of its own. */
public abstract class LevelMemory extends SavedData
{
    /** The one memory of this name, read from the file when it is first asked for. */
    public static <T extends LevelMemory> T of(ServerLevel level, String name, Supplier<T> empty, Function<CompoundTag, T> load)
    {
        return level.getDataStorage().computeIfAbsent(new SavedData.Factory<>(empty, (tag, registries) -> load.apply(tag)), name);
    }

    protected abstract void write(CompoundTag tag);

    @Override
    public final CompoundTag save(CompoundTag tag, HolderLookup.Provider registries)
    {
        write(tag);
        return tag;
    }
}
