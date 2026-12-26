package com.wolffsmod.waterwildlife.ecology;

/**
 * How large a shoal turns out. Counts of real ones, from tuna to anchovies, find no usual size: the larger, the rarer, as a power law up to a
 * limit (Bonabeau and others 1999, PNAS 96:4472-4477; Niwa 2003, J. Theor. Biol. 224:451-457). For they meet and part all the time.
 */
public final class Shoals
{
    /** A group of fewer is a pair or a family and does not break up. */
    private static final int SMALLEST_SHOAL = 4;

    private Shoals()
    {}

    /**
     * A size n is drawn as often as 1 / n says, so there are as many shoals of 5 to 10 fish as of 25 to 50.
     *
     * @param most
     *            the largest shoal of the species
     * @param chance
     *            from 0 to 1
     */
    public static int size(Habitat habitat, int most, double chance)
    {
        int fewest = fewest(habitat);
        double largest = Math.max(fewest, most) + 1.0;
        return Math.min((int) (fewest * Math.pow(largest / fewest, chance)), Math.max(fewest, most));
    }

    /** Some have lost most of their company. */
    static int fewest(Habitat habitat)
    {
        return habitat.minGroup() < SMALLEST_SHOAL ? habitat.minGroup() : (habitat.minGroup() + 1) / 2;
    }
}
