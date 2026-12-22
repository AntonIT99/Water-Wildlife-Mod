package com.wolffsmod.waterwildlife.platform;

import net.minecraftforge.common.ForgeConfigSpec;

/** The common config, waterwildlife-common.toml. Keep names, defaults and comments equal in both versions. */
public final class WildlifeConfig
{
    static final ForgeConfigSpec SPEC;

    private static final ForgeConfigSpec.BooleanValue DISABLE_VANILLA_FISH;

    static
    {
        ForgeConfigSpec.Builder builder = new ForgeConfigSpec.Builder();
        builder.push("spawning");
        DISABLE_VANILLA_FISH = builder
            .comment("Stop vanilla cod, salmon, tropical fish and pufferfish from spawning naturally.", "Fish already in the world, spawn eggs, buckets, spawners and commands are not affected.")
            .define("disableVanillaFish", false);
        builder.pop();
        SPEC = builder.build();
    }

    private WildlifeConfig()
    {}

    public static boolean disableVanillaFish()
    {
        return DISABLE_VANILLA_FISH.get();
    }
}
