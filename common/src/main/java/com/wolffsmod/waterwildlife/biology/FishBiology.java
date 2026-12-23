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
 *            length from which all of them are males in colours of their own, in cm, or below which they are if males are
 *            the smaller sex; {@link #ONE_COLOUR} if size does not show in the colours. Those are the texture of the
 *            species with "_male" added to its name
 * @param hunting
 *            how it hunts other fish, or null if it does not
 * @param venom
 *            how long a prick by its spines poisons a player, in seconds; {@link #NOT_VENOMOUS} if it has none
 * @param breathInterval
 *            how long it stays under between two breaths of air, in seconds; {@link #BREATHES_WATER} if its gills are enough
 * @param smallMales
 *            whether males are the smaller sex
 * @param body
 *            what kind of body it has
 */
public record FishBiology(String scientificName, double modelLength, double typicalLength, double minLength, double maxLength, double weightFactor, double weightExponent, double cruiseSpeed,
    double burstSpeed, double solitaryLength, int maxShoal, Activity activity, SwimLevel swimLevel, SwimStyle swimStyle, double bodyWidth, double mouthHeight, double maleLength,
    @Nullable Hunting hunting, int venom, int breathInterval, boolean smallMales, BodyPlan body)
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

    /** Of species with the body of a fish and, if size tells the sexes apart, with males that are the larger ones. */
    public FishBiology(String scientificName, double modelLength, double typicalLength, double minLength, double maxLength, double weightFactor, double weightExponent, double cruiseSpeed,
        double burstSpeed, double solitaryLength, int maxShoal, Activity activity, SwimLevel swimLevel, SwimStyle swimStyle, double bodyWidth, double mouthHeight, double maleLength,
        @Nullable Hunting hunting, int venom, int breathInterval)
    {
        this(scientificName, modelLength, typicalLength, minLength, maxLength, weightFactor, weightExponent, cruiseSpeed, burstSpeed, solitaryLength, maxShoal, activity, swimLevel, swimStyle,
            bodyWidth, mouthHeight, maleLength, hunting, venom, breathInterval, false, BodyPlan.FISH);
    }

    /** The same animal, but with males that are the smaller sex. */
    public FishBiology withSmallMales()
    {
        return with(true, this.body);
    }

    /** The same animal, but with another kind of body. */
    public FishBiology withBody(BodyPlan body)
    {
        return with(this.smallMales, body);
    }

    private FishBiology with(boolean smallMales, BodyPlan body)
    {
        return new FishBiology(this.scientificName, this.modelLength, this.typicalLength, this.minLength, this.maxLength, this.weightFactor, this.weightExponent, this.cruiseSpeed, this.burstSpeed,
            this.solitaryLength, this.maxShoal, this.activity, this.swimLevel, this.swimStyle, this.bodyWidth, this.mouthHeight, this.maleLength, this.hunting, this.venom, this.breathInterval,
            smallMales, body);
    }

    /** Whether the colours of males differ, which is then told by the length. */
    public boolean hasMaleColours()
    {
        return this.maleLength != ONE_COLOUR;
    }

    /** Whether one of this length is a male in colours of its own. */
    public boolean isMale(double length)
    {
        return hasMaleColours() && length < this.maleLength == this.smallMales;
    }

    /** A length that shows a male, for a picture of both sexes. */
    public double maleExample()
    {
        return (this.maleLength + (this.smallMales ? this.minLength : this.maxLength)) / 2.0;
    }

    /** A length that shows a female, or any animal if both look the same. */
    public double femaleExample()
    {
        return this.smallMales ? (this.maleLength + this.maxLength) / 2.0 : this.typicalLength;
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
