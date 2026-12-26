package com.wolffsmod.waterwildlife.biology;

import net.minecraft.world.level.Level;

/** When an animal leaves the water for a while of its own accord. */
public enum Ashore
{
    NEVER,
    /** Lies in the sun to warm up. */
    BASKING,
    /** Looks for food where it does not dry out: after dark and in the rain. */
    WET_NIGHTS,
    /** Spends as much time there as in the sea, to rest, to digest and to shed its skin. */
    RESTING,
    /** Creeps up the rock until it is out of the water, and holds on there. */
    CLINGING;

    public boolean isGoodTime(Level level)
    {
        return switch (this)
        {
            case NEVER -> false;
            case RESTING, CLINGING -> true;
            case BASKING -> level.isDay() && !level.isRaining();
            case WET_NIGHTS -> level.isNight() && level.isRaining();
        };
    }
}
