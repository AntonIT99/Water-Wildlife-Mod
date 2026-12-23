package com.wolffsmod.waterwildlife.ecology;

import org.jetbrains.annotations.Nullable;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.function.Predicate;

/** Which species takes a bait, in a water of which only the {@link Community} is known. */
public final class BaitDraw
{
    /** How much less an animal bites while its kind rests. */
    public static final double RESTING = 0.2;
    private static final double FEWEST_BITES = 0.1;

    private BaitDraw()
    {}

    /**
     * How likely each species is to bite, relative to the others.
     *
     * @param community
     *            each species with its share of its guild
     */
    public static <S extends Inhabitant> Map<S, Double> chances(Map<S, Double> community, Predicate<S> resting)
    {
        Map<S, Double> chances = new LinkedHashMap<>();
        community.forEach((species, share) ->
        {
            // A jellyfish does not bite.
            if (species.habitat().guild() != Guild.DRIFTER)
                chances.put(species, species.habitat().guild().share() * share * (resting.test(species) ? RESTING : 1.0));
        });
        return chances;
    }

    /** How full a water is for whoever fishes in it: the levels of its species, each weighed by how often it bites. */
    public static <S> double level(Map<S, Double> chances, Map<S, Double> levels)
    {
        double all = chances.values().stream().mapToDouble(Double::doubleValue).sum();
        return all == 0.0 ? 1.0 : chances.entrySet().stream().mapToDouble(entry -> entry.getValue() * levels.getOrDefault(entry.getKey(), 1.0)).sum() / all;
    }

    /**
     * The part of the usual bites that comes in a water of this level. The root, because hungry fish find a
     * bait from farther away. Never none at all, for there are vanilla's fish and an old boot too.
     */
    public static double bites(double level)
    {
        return Math.max(FEWEST_BITES, Math.sqrt(Math.min(1.0, level)));
    }

    /**
     * @param roll
     *            from 0 to 1, without 1
     * @return null if nothing lives there
     */
    @Nullable
    public static <S> S draw(Map<S, Double> chances, double roll)
    {
        double left = roll * chances.values().stream().mapToDouble(Double::doubleValue).sum();
        S last = null;
        for (Map.Entry<S, Double> entry : chances.entrySet())
        {
            last = entry.getKey();
            left -= entry.getValue();
            if (left < 0.0)
                break;
        }
        return last;
    }
}
