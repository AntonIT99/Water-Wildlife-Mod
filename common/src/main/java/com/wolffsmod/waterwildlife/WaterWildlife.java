package com.wolffsmod.waterwildlife;

import net.minecraft.resources.ResourceLocation;

import java.util.Objects;

/** Names every other class agrees on. The mod's entry points are in the version modules. */
public final class WaterWildlife
{
    public static final String MOD_ID = "waterwildlife";

    private WaterWildlife()
    {}

    /** tryBuild, because it is the one way to make a ResourceLocation that both versions have. */
    public static ResourceLocation id(String path)
    {
        return Objects.requireNonNull(ResourceLocation.tryBuild(MOD_ID, path), path);
    }
}
