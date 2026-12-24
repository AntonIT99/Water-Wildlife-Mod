package com.wolffsmod.waterwildlife.biology;

/**
 * How high a species leaps to get up a waterfall. It is measured in body lengths and not taken from the greatest speed: below a
 * fall fish get higher than that allows, helped by the water that wells up there and by their tail, which beats until it is out.
 *
 * @param lengths
 *            greatest height of a leap, in body lengths
 * @param greatestHeight
 *            greatest height for the largest ones too, in metres
 */
public record Climb(double lengths, double greatestHeight)
{
    /** How high one of this length, in blocks, can leap above the water below the fall. */
    public double reach(double length)
    {
        return Math.min(this.lengths * length, this.greatestHeight);
    }

    /**
     * The leap that is highest after this distance.
     *
     * @param depth
     *            how far below the surface it starts, where it does not lose speed yet
     */
    public static Leap.Launch launch(double height, double depth, double distance)
    {
        double up = Math.sqrt(2.0 * Leap.GRAVITY * height);
        return new Leap.Launch(up, distance / (depth / up + up / Leap.GRAVITY));
    }
}
