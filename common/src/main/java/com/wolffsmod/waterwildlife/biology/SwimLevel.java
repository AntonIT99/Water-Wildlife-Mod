package com.wolffsmod.waterwildlife.biology;

/** Where between surface and bottom a species prefers to swim. */
public enum SwimLevel
{
    NEAR_BOTTOM, MIDWATER, NEAR_SURFACE,
    /** In open water, but never higher than its habitat says: the twilight and the dark below it. */
    DEEP,
    /** The same by day. After dark it rises towards the surface, where its food is. */
    DEEP_BY_DAY;

    /** How many blocks of water one that rises at night uses then. */
    public static final int NIGHT_LAYER = 9;
}
