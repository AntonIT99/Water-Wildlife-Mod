package com.wolffsmod.waterwildlife.ecology;

/**
 * What a tank offers its animals and how they grow in it. Lengths are in cm where they are compared with those of a
 * species, and room is in blocks, of which one is a cubic metre.
 *
 * @param spacePerFish
 *            multiplies the room each one needs; 0 lets any number live anywhere
 * @param growthSpeed
 *            multiplies how fast they grow; 0 stops them
 */
public record TankRules(double spacePerFish, double growthSpeed)
{
    /** The room of one animal is a cube this many body lengths wide. */
    private static final double SPACE_LENGTHS = 5.0;
    /** Not even the smallest needs less, or a single block would hold hundreds. */
    private static final double SMALLEST_SPACE = 0.1;
    /** It also needs a stretch this many body lengths long to swim along. */
    private static final double STRETCH_LENGTHS = 3.0;
    private static final double CENTIMETRES = 100.0;

    /** Length of the young when they appear, as a share of the usual length of the species. */
    private static final double YOUNG = 0.15;
    /** Length at which it can spawn, likewise. An estimate: published lengths at first maturity lie around it. */
    private static final double MATURE = 0.7;
    private static final double FEWEST_DAYS = 2.0;
    private static final double MOST_DAYS = 10.0;
    /** Grown-up fish go on growing, but no longer as fast. */
    private static final double ADULT_GROWTH = 0.5;

    /** How much one block of ice or magma changes the climate of a tank, on the scale of {@link Habitat#minTemperature()}. */
    private static final double WARMTH_PER_BLOCK = 0.25;
    private static final double GREATEST_CHANGE = 1.5;
    /** Kept animals put up with a little more than those that settle by themselves. */
    private static final double TOLERANCE = 0.1;
    /** The warmest sea there is. A tank of sea water in a desert house is no warmer. */
    private static final double WARMEST_SEA = 1.0;

    /** Who shoals only spawns in company. */
    public static final int SMALLEST_GROUP = 4;
    public static final int PAIR = 2;

    // ---- room

    public double space(double length)
    {
        return this.spacePerFish * Math.max(SMALLEST_SPACE, Math.pow(SPACE_LENGTHS * length / CENTIMETRES, 3.0));
    }

    /**
     * The length up to which one can grow here.
     *
     * @param free
     *            room that the others leave it
     * @param longest
     *            the longest straight stretch of water, in blocks
     */
    public double longestFor(double free, double longest)
    {
        if (this.spacePerFish == 0.0)
            return Double.POSITIVE_INFINITY;
        if (free <= 0.0)
            return 0.0;
        double width = Math.cbrt(free / this.spacePerFish) / SPACE_LENGTHS;
        return CENTIMETRES * Math.min(width, longest / STRETCH_LENGTHS);
    }

    /** What a tank would have to have more of for an animal to thrive. */
    public enum Lack
    {
        NOTHING, STRETCH, WATER, FREE_WATER
    }

    /** What is missing for one of this length, the hardest to mend first. */
    public Lack lack(double length, double volume, double others, double longest)
    {
        if (this.spacePerFish == 0.0)
            return Lack.NOTHING;
        if (longest < stretch(length) - 1.0E-6)
            return Lack.STRETCH;
        if (volume < space(length) - 1.0E-6)
            return Lack.WATER;
        return volume - others < space(length) - 1.0E-6 ? Lack.FREE_WATER : Lack.NOTHING;
    }

    /** How far one of this length needs to be able to swim straight on, in blocks. */
    public static double stretch(double length)
    {
        return STRETCH_LENGTHS * length / CENTIMETRES;
    }

    /** How many young there is room for, which count as grown up already: else the tank would be too full a few days later. */
    public int roomForYoung(double free, double longest, double typicalLength)
    {
        double grown = matureLength(typicalLength);
        double space = space(grown);
        if (longestFor(space, longest) < grown - 1.0E-6)
            return 0;
        return space == 0.0 ? Integer.MAX_VALUE : (int) Math.max(0.0, Math.floor(free / space + 1.0E-6));
    }

    // ---- growing

    public static double youngLength(double typicalLength)
    {
        return YOUNG * typicalLength;
    }

    public static double matureLength(double typicalLength)
    {
        return MATURE * typicalLength;
    }

    /** The same for one that stays far smaller than most of its kind, as the dwarf males of anglerfish do. */
    public static double matureLength(double typicalLength, double finalLength)
    {
        double mature = matureLength(typicalLength);
        return finalLength > mature ? mature : MATURE * finalLength;
    }

    /** From the first day until it can spawn. Days in the game stand for months, but slow species stay the slower ones. */
    public static double daysToMaturity(double years)
    {
        return Math.min(MOST_DAYS, Math.max(FEWEST_DAYS, 3.0 * Math.sqrt(years)));
    }

    /**
     * The length after some days, by the curve that fish really follow (von Bertalanffy): the closer to its final length, the
     * slower it grows.
     *
     * @param finalLength
     *            what this individual would reach in the end
     * @param limit
     *            what its tank allows. It never shrinks to that
     */
    public double grow(double length, double typicalLength, double finalLength, double years, double days, double limit)
    {
        double mature = matureLength(typicalLength, finalLength);
        if (days <= 0.0 || this.growthSpeed == 0.0 || length >= finalLength)
            return length;
        double rate = Math.log((finalLength - youngLength(typicalLength)) / (finalLength - mature)) / daysToMaturity(years);
        double left = days * this.growthSpeed;
        double grown = length;
        if (length < mature)
        {
            double needed = Math.log((finalLength - length) / (finalLength - mature)) / rate;
            if (left < needed)
                return Math.max(length, Math.min(limit, finalLength - (finalLength - length) * Math.exp(-rate * left)));
            left -= needed;
            grown = mature;
        }
        grown = finalLength - (finalLength - grown) * Math.exp(-rate * ADULT_GROWTH * left);
        return Math.max(length, Math.min(limit, grown));
    }

    /** Days until it can spawn, if nothing holds it up. */
    public double daysLeft(double length, double typicalLength, double finalLength, double years)
    {
        double mature = matureLength(typicalLength, finalLength);
        if (length >= mature)
            return 0.0;
        if (this.growthSpeed == 0.0)
            return Double.POSITIVE_INFINITY;
        double rate = Math.log((finalLength - youngLength(typicalLength)) / (finalLength - mature)) / daysToMaturity(years);
        return Math.log((finalLength - length) / (finalLength - mature)) / (rate * this.growthSpeed);
    }

    // ---- warmth

    public static double temperature(double climate, boolean sea, int warm, int cold)
    {
        double change = Math.max(-GREATEST_CHANGE, Math.min(GREATEST_CHANGE, WARMTH_PER_BLOCK * (warm - cold)));
        return (sea ? Math.min(climate, WARMEST_SEA) : climate) + change;
    }

    /** Below 0 if it is too cold there, above 0 if it is too warm, and 0 if it is right. */
    public static int compareWarmth(double temperature, Habitat habitat)
    {
        if (temperature < habitat.minTemperature() - TOLERANCE)
            return -1;
        return temperature > habitat.maxTemperature() + TOLERANCE ? 1 : 0;
    }
}
