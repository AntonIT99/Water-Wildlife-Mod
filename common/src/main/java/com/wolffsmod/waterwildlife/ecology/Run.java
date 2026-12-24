package com.wolffsmod.waterwildlife.ecology;

/**
 * When a fish of the sea climbs rivers to spawn. Its year is one cycle of the moon, because the game has no seasons and the
 * moon is a calendar that everyone can read. Populations and growth pass in days here too.
 */
public enum Run
{
    NONE(0, 7),
    /** From the first day after full moon until the night before new moon. */
    SPRING(1, 3),
    /** From the first day after new moon until the night before full moon. */
    AUTUMN(5, 7);

    private static final double AT_ITS_HEIGHT = 1.5;

    private final int first;
    private final int last;

    Run(int first, int last)
    {
        this.first = first;
        this.last = last;
    }

    /**
     * How many there are in rivers, as a part of the usual number.
     *
     * @param otherwise
     *            the part that is there outside the run, too early or too late. With 1, there are no runs
     * @param moonPhase
     *            as Minecraft counts it: 0 is full moon, 4 is new moon
     */
    public double strength(int moonPhase, double otherwise)
    {
        if (this == NONE || otherwise >= 1.0)
            return 1.0;
        return moonPhase >= this.first && moonPhase <= this.last ? AT_ITS_HEIGHT : otherwise;
    }
}
