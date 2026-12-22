package com.wolffsmod.waterwildlife.platform;

import net.minecraftforge.fml.loading.FMLLoader;

public final class PlatformEnvironment
{
    private PlatformEnvironment()
    {}

    /** True in a development run, false in any real installation. */
    public static boolean isDevelopment()
    {
        return !FMLLoader.isProduction();
    }
}
