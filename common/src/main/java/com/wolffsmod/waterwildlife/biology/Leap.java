package com.wolffsmod.waterwildlife.biology;

import net.minecraft.util.Mth;
import net.minecraft.util.RandomSource;

/**
 * How a species shoots out of the water when something startles it: a player, a blow, or a boat that is rowed past. It leaves
 * the water no faster than it can swim, so small ones leap less high than large ones.
 *
 * @param share
 *            part of the startled animals that leap; the others only flee
 * @param greatestHeight
 *            greatest height above the water, in metres
 */
public record Leap(double share, double greatestHeight)
{
    private static final double TICKS_PER_SECOND = 20.0;
    /** That of the earth, in blocks per tick and tick. Vanilla's is three times as strong, and would allow only a third of the height. */
    public static final double GRAVITY = 9.81 / (TICKS_PER_SECOND * TICKS_PER_SECOND);
    /** The least part of its greatest speed with which one leaps. */
    private static final double LEAST_EFFORT = 0.7;
    private static final double FLATTEST = 50.0;
    private static final double STEEPEST = 80.0;

    /** How fast it leaves the water, in blocks per tick. */
    public record Launch(double up, double forward)
    {
        /** Height of the arc above the place where it leaves the water, in blocks. */
        public double height()
        {
            return this.up * this.up / (2.0 * GRAVITY);
        }
    }

    /**
     * @param burst
     *            the greatest speed of this animal, in blocks per second
     */
    public Launch launch(double burst, RandomSource random)
    {
        double speed = burst / TICKS_PER_SECOND * (LEAST_EFFORT + (1.0 - LEAST_EFFORT) * random.nextDouble());
        double angle = (FLATTEST + (STEEPEST - FLATTEST) * random.nextDouble()) * Mth.DEG_TO_RAD;
        return new Launch(Math.min(speed * Math.sin(angle), Math.sqrt(2.0 * GRAVITY * this.greatestHeight)), speed * Math.cos(angle));
    }
}
