package com.wolffsmod.waterwildlife.biology;

import org.jetbrains.annotations.Nullable;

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
 *            whether it rests at night, by day or not at all
 * @param swimLevel
 *            where in the water it keeps
 * @param swimStyle
 *            whether it keeps swimming, lies in wait or stays at a home
 * @param bodyWidth
 *            greatest width of the body without fins, as a share of the total length
 * @param mouthHeight
 *            how high the jaws meet above y = 0 of the model, as a share of the total length: long fins below the belly count
 * @param maleLength
 *            length from which all of them are males in colours of their own, in cm; {@link #ONE_COLOUR} if size does
 *            not show in the colours. Those are the texture of the species with "_male" added to its name
 * @param hunting
 *            how it hunts other fish, or null if it does not
 * @param venom
 *            how long a prick by its spines poisons a player, in seconds; {@link #NOT_VENOMOUS} if it has none
 * @param breathInterval
 *            how long it stays under between two breaths of air, in seconds; {@link #BREATHES_WATER} if its gills are enough
 * @param body
 *            what kind of body it has
 */
public record FishBiology(String scientificName, double modelLength, double typicalLength, double minLength, double maxLength, double weightFactor, double weightExponent, double cruiseSpeed,
    double burstSpeed, double solitaryLength, int maxShoal, Activity activity, SwimLevel swimLevel, SwimStyle swimStyle, double bodyWidth, double mouthHeight, double maleLength,
    @Nullable Hunting hunting, int venom, int breathInterval, BodyPlan body)
{
    public static final double NEVER_SOLITARY = Double.POSITIVE_INFINITY;
    public static final double ONE_COLOUR = Double.POSITIVE_INFINITY;
    public static final int NOT_VENOMOUS = 0;
    public static final int BREATHES_WATER = 0;

    /** How many standard deviations lie between the typical length and either end of the range: about one fish in 400 reaches one. */
    private static final double DEVIATIONS_TO_LIMIT = 3.0;
    private static final double PLAYER_HEALTH = 20.0;
    private static final double PLAYER_MASS = 75.0;
    /** A fish of this weight, in kg, is one portion. */
    private static final double PORTION = 0.1;

    /** Of most species, which have no venom and breathe with their gills. */
    public FishBiology(String scientificName, double modelLength, double typicalLength, double minLength, double maxLength, double weightFactor, double weightExponent, double cruiseSpeed,
        double burstSpeed, double solitaryLength, int maxShoal, Activity activity, SwimLevel swimLevel, SwimStyle swimStyle, double bodyWidth, double mouthHeight, double maleLength,
        @Nullable Hunting hunting)
    {
        this(scientificName, modelLength, typicalLength, minLength, maxLength, weightFactor, weightExponent, cruiseSpeed, burstSpeed, solitaryLength, maxShoal, activity, swimLevel, swimStyle,
            bodyWidth, mouthHeight, maleLength, hunting, NOT_VENOMOUS, BREATHES_WATER);
    }

    /** Of every fish. */
    public FishBiology(String scientificName, double modelLength, double typicalLength, double minLength, double maxLength, double weightFactor, double weightExponent, double cruiseSpeed,
        double burstSpeed, double solitaryLength, int maxShoal, Activity activity, SwimLevel swimLevel, SwimStyle swimStyle, double bodyWidth, double mouthHeight, double maleLength,
        @Nullable Hunting hunting, int venom, int breathInterval)
    {
        this(scientificName, modelLength, typicalLength, minLength, maxLength, weightFactor, weightExponent, cruiseSpeed, burstSpeed, solitaryLength, maxShoal, activity, swimLevel, swimStyle,
            bodyWidth, mouthHeight, maleLength, hunting, venom, breathInterval, BodyPlan.FISH);
    }

    public double massKilograms(double length)
    {
        return this.weightFactor * Math.pow(length, this.weightExponent) / 1000.0;
    }

    /**
     * How many fillets a fish gives. They follow the square root of its mass, as health does: else a large
     * pike would feed a village for weeks.
     */
    public int fillets(double length)
    {
        return (int) Math.max(1, Math.round(Math.sqrt(massKilograms(length) / PORTION)));
    }

    /**
     * Health in half hearts, measured against a player. With the square root of the mass a perch keeps
     * a health bar at all, and a blue whale stays below vanilla's limit of 1024.
     */
    public double health(double length)
    {
        return Math.max(1.0, Math.round(PLAYER_HEALTH * Math.sqrt(massKilograms(length) / PLAYER_MASS)));
    }

    /**
     * A length for a new individual: half of them are shorter than the typical one and half are longer.
     * Each side has a spread of its own, because most species grow much further beyond their usual
     * length than they stay below it.
     */
    public double randomLength(RandomSource random)
    {
        double deviations = random.nextGaussian();
        double limit = deviations < 0.0 ? this.minLength : this.maxLength;
        return clampLength(this.typicalLength + Math.abs(deviations) * (limit - this.typicalLength) / DEVIATIONS_TO_LIMIT);
    }

    public double clampLength(double length)
    {
        return Mth.clamp(length, this.minLength, this.maxLength);
    }
}
