package com.wolffsmod.waterwildlife.biology;

/** How a species spends its time while it is active. */
public enum SwimStyle
{
    /** Keeps swimming about. */
    CRUISING,
    /**
     * Swims on and on, for large sharks that breathe by swimming. It never hovers, turns in curves, and a diver who is only near does
     * not drive it away: now and then it comes past to have a look.
     */
    ROVING,
    /** Hangs still in cover for minutes and then moves to another place. */
    LURKING,
    /** Stays within a few blocks of one place, such as an anemone, for good. */
    HOMEBOUND,
    /** Holds on to a water plant for minutes and all night, and then swims slowly to another within a few blocks. */
    HOLDING,
    /** Lies on the bottom, trusting its camouflage, and seldom moves to another place. */
    RESTING,
    /** Creeps over the bottom, with many stops, and only swims to escape. */
    CRAWLING,
    /** Stands in a hole in soft ground with its front part out, and withdraws into it from danger and to rest. */
    BURROWING,
    /** Walks over the bottom on legs, with long stops, and now and then a little way ashore. */
    WALKING,
    /** Goes where the current goes, and pulses just enough to choose its depth. */
    DRIFTING,
    /** Lies on the surface, and the wind takes it along. */
    FLOATING;

    /** Whether it keeps still and lets its food come close. */
    public boolean liesInWait()
    {
        return this == LURKING || this == RESTING;
    }

    /** Whether it lies on the ground itself and does not swim above it. */
    public boolean staysOnBottom()
    {
        return this == RESTING || this == CRAWLING || this == WALKING;
    }
}
