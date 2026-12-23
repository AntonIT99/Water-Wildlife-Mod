package com.wolffsmod.waterwildlife.biology;

/**
 * How a species breeds.
 *
 * @param place
 *            where it spawns
 * @param maturity
 *            age at which it first spawns, in years; where the sexes differ, the mean of both
 * @param isPlacePublished
 *            false if the place is inferred from related species, which the field guide must not tell as a fact
 * @param isMaturityPublished
 *            the same for the age
 */
public record Breeding(SpawningPlace place, double maturity, boolean isPlacePublished, boolean isMaturityPublished)
{
    public Breeding
    {
        if (maturity <= 0.0)
            throw new IllegalArgumentException("Contradictory breeding");
    }
}
