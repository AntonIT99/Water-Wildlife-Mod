package com.wolffsmod.waterwildlife.biology;

import net.minecraft.util.Mth;

/**
 * How a fish shoots insects off plants above the water, with a jet from its mouth.
 *
 * @param range
 *            how far it hits, in metres
 */
public record Spit(double range)
{
    /** Of a target right before its mouth and of one at the end of its range. That it falls with the distance is known, by how much is an estimate. */
    private static final double BEST = 0.95;
    private static final double WORST = 0.45;

    /** The share of shots that hit something so many metres away. */
    public double accuracy(double distance)
    {
        return distance > this.range ? 0.0 : Mth.lerp(distance / this.range, BEST, WORST);
    }
}
