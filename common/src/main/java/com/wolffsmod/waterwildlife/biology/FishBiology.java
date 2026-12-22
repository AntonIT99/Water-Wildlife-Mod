package com.wolffsmod.waterwildlife.biology;

import net.minecraft.util.Mth;
import net.minecraft.util.RandomSource;

/**
 * What is known about a species, in the units the literature uses. Size, mass, health, speed and
 * shoaling all follow from these numbers, so a new species states facts and not game values.
 *
 * @param scientificName
 *            the Latin name, the same in every language
 * @param modelLength
 *            total length the model was built at, in cm
 * @param typicalLength
 *            most common total length in the wild, in cm
 * @param lengthDeviation
 *            standard deviation of that length, in cm
 * @param minLength
 *            smallest individual that spawns, in cm
 * @param maxLength
 *            largest individual that spawns, in cm
 * @param weightFactor
 *            a of the length-weight relationship W = a * L^b, with W in grams and L in cm
 * @param weightExponent
 *            b of the same relationship
 * @param cruiseSpeed
 *            unhurried swimming, in body lengths per second
 * @param burstSpeed
 *            fleeing, in body lengths per second
 * @param solitaryLength
 *            length from which individuals no longer keep to a shoal, in cm; {@link #NEVER_SOLITARY} if none do
 * @param maxShoal
 *            how many fish one shoal holds
 * @param activity
 *            whether it rests at night
 * @param swimLevel
 *            where in the water it keeps
 */
public record FishBiology(String scientificName, double modelLength, double typicalLength, double lengthDeviation, double minLength, double maxLength, double weightFactor, double weightExponent,
    double cruiseSpeed, double burstSpeed, double solitaryLength, int maxShoal, Activity activity, SwimLevel swimLevel)
{
    public static final double NEVER_SOLITARY = Double.POSITIVE_INFINITY;

    private static final double PLAYER_HEALTH = 20.0;
    private static final double PLAYER_MASS = 75.0;

    public double massKilograms(double length)
    {
        return this.weightFactor * Math.pow(length, this.weightExponent) / 1000.0;
    }

    /**
     * Health in half hearts, measured against a player. With the square root of the mass a perch keeps
     * a health bar at all, and a blue whale stays below vanilla's limit of 1024.
     */
    public double health(double length)
    {
        return Math.max(1.0, Math.round(PLAYER_HEALTH * Math.sqrt(massKilograms(length) / PLAYER_MASS)));
    }

    /** A length for a new individual: mostly near the typical one, rarely a very small or large one. */
    public double randomLength(RandomSource random)
    {
        return clampLength(this.typicalLength + random.nextGaussian() * this.lengthDeviation);
    }

    public double clampLength(double length)
    {
        return Mth.clamp(length, this.minLength, this.maxLength);
    }
}
