package com.wolffsmod.waterwildlife.biology;

/**
 * How a species that lives on other fish feeds.
 *
 * @param smallestPrey
 *            length of the smallest fish worth a strike, as a share of the hunter's own
 * @param largestPrey
 *            length of the largest fish it can swallow, as a share of its own
 * @param dailyRation
 *            what it eats in a day, as a share of its own weight
 * @param strikeDistance
 *            how near the prey has to be to its mouth, in its own body lengths
 * @param strikeSuccess
 *            share of strikes that the prey does not notice in time, from 0 to 1
 */
public record Hunting(double smallestPrey, double largestPrey, double dailyRation, double strikeDistance, double strikeSuccess)
{
    private static final int TICKS_PER_DAY = 24000;

    public boolean suits(double hunterLength, double preyLength)
    {
        return preyLength >= this.smallestPrey * hunterLength && preyLength <= this.largestPrey * hunterLength;
    }

    /** How long a meal lasts, in ticks: a large one for days. */
    public int satedTicks(double hunterMass, double preyMass)
    {
        return (int) (preyMass / hunterMass / this.dailyRation * TICKS_PER_DAY);
    }
}
