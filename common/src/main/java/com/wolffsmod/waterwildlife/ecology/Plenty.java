package com.wolffsmod.waterwildlife.ecology;

/**
 * Small fish are not equally many everywhere and always: some days a bay teems with them, on others the same bay is quiet. This says how many
 * there are at a place and time, as a part of the most there can be. It follows from the seed, so nothing has to be saved, and
 * changes little by little, or shoals would vanish at a border. How much and how fast is an estimate.
 */
public final class Plenty
{
    /** What there is at the worst. Below that, not all shoals of a water would find room. */
    public static final double LEAST = 0.5;
    /** What there is on average. */
    public static final double USUAL = 0.75;
    /** From one good place to the next bad one, in blocks. */
    private static final double DISTANCE = 256.0;
    private static final double TICKS = 2.0 * 24000.0;

    private Plenty()
    {}

    /** From {@link #LEAST} to 1. */
    public static double at(long seed, double x, double z, long time)
    {
        double cellX = x / DISTANCE;
        double cellZ = z / DISTANCE;
        double period = time / TICKS;
        long before = (long) Math.floor(period);
        double chance = mix(during(seed, cellX, cellZ, before), during(seed, cellX, cellZ, before + 1L), period - before);
        return LEAST + (1.0 - LEAST) * even(chance);
    }

    private static double during(long seed, double cellX, double cellZ, long period)
    {
        int x = (int) Math.floor(cellX);
        int z = (int) Math.floor(cellZ);
        String name = "plenty/" + period;
        double north = mix(SeedHash.of(seed, name, x, z), SeedHash.of(seed, name, x + 1, z), cellX - x);
        double south = mix(SeedHash.of(seed, name, x, z + 1), SeedHash.of(seed, name, x + 1, z + 1), cellX - x);
        return mix(north, south, cellZ - z);
    }

    private static double mix(double from, double to, double part)
    {
        double smooth = part * part * (3.0 - 2.0 * part);
        return from + (to - from) * smooth;
    }

    /** Between all those corners, most values are middling. This spreads them again, so that good and bad times are as frequent as the usual ones. */
    private static double even(double chance)
    {
        double spread = Math.max(0.0, Math.min(1.0, 0.5 + (chance - 0.5) * 1.6));
        return spread * spread * (3.0 - 2.0 * spread);
    }
}
