package com.wolffsmod.waterwildlife.platform;

import net.minecraftforge.common.ForgeConfigSpec;

/** The common config, waterwildlife-common.toml. Keep names, defaults and comments equal in both versions. */
public final class WildlifeConfig
{
    static final ForgeConfigSpec SPEC;

    private static final ForgeConfigSpec.BooleanValue DISABLE_VANILLA_FISH;
    private static final ForgeConfigSpec.IntValue MAX_ANIMALS_PER_PLAYER;

    static
    {
        ForgeConfigSpec.Builder builder = new ForgeConfigSpec.Builder();
        builder.push("spawning");
        DISABLE_VANILLA_FISH = builder.comment("Stop vanilla cod, salmon, tropical fish and pufferfish from spawning naturally.", "The rod then catches them only where no fish of this mod lives.",
            "Fish already in the world, spawn eggs, buckets, spawners and commands are not affected.").define("disableVanillaFish", false);
        MAX_ANIMALS_PER_PLAYER = builder.comment("Most animals of this mod that settle around one player by themselves. Fewer save server time; 0 turns their spawning off.",
            "Species share this number, so a lower one makes waters emptier but not poorer in species.").defineInRange("maxAnimalsPerPlayer", 100, 0, 400);
        builder.pop();
        SPEC = builder.build();
    }

    private WildlifeConfig()
    {}

    public static boolean disableVanillaFish()
    {
        return DISABLE_VANILLA_FISH.get();
    }

    public static int maxAnimalsPerPlayer()
    {
        return MAX_ANIMALS_PER_PLAYER.get();
    }
}
