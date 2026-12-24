package com.wolffsmod.waterwildlife.biology;

/**
 * How a hunter stuns its prey before it takes it, so that this can no longer dart aside.
 *
 * @param means
 *            what it does that with
 * @param reach
 *            how far from the prey others are stunned too, in body lengths of the hunter
 * @param seconds
 *            how long they cannot move
 * @param volts
 *            the greatest voltage on record, or 0 for a blow
 */
public record Stun(Means means, double reach, double seconds, int volts)
{
    /** So many volts cost a player half a heart. An estimate: a shock hurts as an electric fence does, and kills nobody who is well. */
    private static final double VOLTS_PER_HALF_HEART = 200.0;

    public enum Means
    {
        SHOCK, BLOW, CLAW
    }

    public static Stun shock(int volts, double reach, double seconds)
    {
        return new Stun(Means.SHOCK, reach, seconds, volts);
    }

    public static Stun tail(double reach, double seconds)
    {
        return new Stun(Means.BLOW, reach, seconds, 0);
    }

    public static Stun saw(double reach, double seconds)
    {
        return new Stun(Means.BLOW, reach, seconds, 0);
    }

    /** With the clubs of a mantis shrimp, which strike so fast that the water boils. They hit no more than what they aim at. */
    public static Stun claw(double seconds)
    {
        return new Stun(Means.CLAW, 0.0, seconds, 0);
    }

    /**
     * What touching the animal costs, in half hearts. Small ones only tingle.
     *
     * @param size
     *            its length as a share of the typical one of its species
     */
    public double harm(double size)
    {
        return this.volts / VOLTS_PER_HALF_HEART * Math.min(1.0, size);
    }
}
