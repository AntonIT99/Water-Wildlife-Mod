package com.wolffsmod.waterwildlife.ecology;

/** Chance that depends on a place alone: the same world always has the same waters. */
final class SeedHash
{
    private SeedHash()
    {}

    /** A number from 0 to 1 for these values. */
    static double of(long seed, String name, int x, int z)
    {
        long hash = mix(seed ^ mix(name.hashCode()));
        hash = mix(hash ^ mix(x * 0x9E3779B97F4A7C15L));
        hash = mix(hash ^ mix(z * 0xC2B2AE3D27D4EB4FL));
        return (hash >>> 11) * 0x1.0p-53;
    }

    /** SplitMix64's finisher. */
    private static long mix(long value)
    {
        long mixed = value + 0x9E3779B97F4A7C15L;
        mixed = (mixed ^ mixed >>> 30) * 0xBF58476D1CE4E5B9L;
        mixed = (mixed ^ mixed >>> 27) * 0x94D049BB133111EBL;
        return mixed ^ mixed >>> 31;
    }
}
