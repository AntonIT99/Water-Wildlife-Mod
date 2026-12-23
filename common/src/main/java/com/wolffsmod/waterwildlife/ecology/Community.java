package com.wolffsmod.waterwildlife.ecology;

import java.util.ArrayList;
import java.util.Collection;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Which species live in a water, and how much of their guild each makes up.
 *
 * <p>
 * The world's seed decides it for cells of 256 by 256 blocks, so that one lake has other fish than
 * the next and still has them tomorrow. They come from the same part of the real world, see {@link Realms}.
 */
public final class Community
{
    public static final int CELL_SIZE = 256;

    private Community()
    {}

    /**
     * The species present, each with its share of its guild. The shares of a guild add up to 1, or to less if a scarce
     * species has too few rivals: then places stay empty.
     *
     * @param realms
     *            which part of the real world the waters take their species from
     */
    public static <S extends Inhabitant> Map<S, Double> of(long seed, int cellX, int cellZ, WaterKind kind, double temperature, double area, Realms realms, Collection<S> all)
    {
        Set<Realm> from = realms.at(cellX, cellZ, kind, temperature, all);
        Map<S, Double> community = new LinkedHashMap<>();
        for (Guild guild : Guild.values())
        {
            List<S> suited = all.stream().filter(species -> species.habitat().guild() == guild && species.habitat().accepts(kind, temperature, area) && species.habitat().isNativeTo(from)).toList();
            List<S> present = new ArrayList<>(suited.stream().filter(species -> rarity(seed, cellX, cellZ, kind, species) < 1.0).toList());
            // Small fish are what a water lives on, so one that could have some always does.
            if (present.isEmpty() && guild == Guild.SMALL_FISH)
                suited.stream().min(Comparator.comparingDouble(species -> rarity(seed, cellX, cellZ, kind, species))).ifPresent(present::add);

            double total = 0.0;
            for (S species : present)
            {
                // From half to one and a half times as many as usual, so no two waters are alike.
                double amount = species.habitat().abundanceIn(kind) * (0.5 + SeedHash.of(seed, species.id() + "/amount/" + kind, cellX, cellZ));
                community.put(species, amount);
                total += amount;
            }
            for (S species : present)
                community.put(species, Math.min(community.get(species) / total, species.habitat().largestShare()));
        }
        return community;
    }

    /** Below 1 if the species is present. */
    private static double rarity(long seed, int cellX, int cellZ, WaterKind kind, Inhabitant species)
    {
        return SeedHash.of(seed, species.id() + "/present/" + kind, cellX, cellZ) / species.habitat().commonness();
    }
}
