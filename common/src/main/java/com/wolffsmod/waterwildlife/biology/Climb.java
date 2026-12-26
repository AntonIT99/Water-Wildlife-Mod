package com.wolffsmod.waterwildlife.biology;

/**
 * How high a species gets up a waterfall, and in which way. Most leap. That is measured in body lengths and not taken from the
 * greatest speed: below a fall fish get higher than that allows, helped by the water that wells up there and by their tail, which
 * beats until it is out. Some small ones hold on to the rock behind the falling water and climb instead.
 *
 * @param lengths
 *            greatest height of a leap, in body lengths; infinite for one that holds on
 * @param greatestHeight
 *            greatest height for the largest ones too, in metres
 * @param pace
 *            how fast it climbs, in body lengths per second with all pauses; 0 for one that leaps
 */
public record Climb(double lengths, double greatestHeight, double pace)
{
    static Climb leaping(double lengths, double greatestHeight)
    {
        return new Climb(lengths, greatestHeight, 0.0);
    }

    static Climb holdingOn(double pace, double greatestHeight)
    {
        return new Climb(Double.POSITIVE_INFINITY, greatestHeight, pace);
    }

    public boolean holdsOn()
    {
        return this.pace > 0.0;
    }

    /** How high one of this length, in blocks, gets above the water below the fall. */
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
