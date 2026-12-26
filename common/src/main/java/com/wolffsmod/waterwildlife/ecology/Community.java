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
    private static final int SMALLEST_SHOAL = 4;
    private static final double SHOAL_ABOVE_LEAST = 1.5;
    /** How many times as many of one shoaling species there can be as of the next. An estimate. */
    private static final double MOST_OF_A_SHOAL = 6.0;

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
        return of(seed, cellX, cellZ, kind, temperature, area, realms, all, all);
    }

    /**
     * @param fitting
     *            those of all species that find room there
     */
    private static <S extends Inhabitant> Map<S, Double> of(long seed, int cellX, int cellZ, WaterKind kind, double temperature, double area, Realms realms, Collection<S> all, Collection<S> fitting)
    {
        Set<Realm> from = realms.at(cellX, cellZ, kind, temperature, all);
        Map<S, Double> suited = new LinkedHashMap<>();
        for (S species : fitting)
            if (species.habitat().accepts(kind, temperature, area) && species.habitat().isNativeTo(from))
                suited.put(species, species.habitat().abundanceIn(kind));
        return settle(seed, cellX, cellZ, kind, suited);
    }

    /** The community of one kind of water in a surveyed region, with what lives in all of that water. */
    public static <S extends Inhabitant> Map<S, Double> of(long seed, WaterBody body, WaterKind kind, WaterSurvey survey, Realms realms, Collection<S> all)
    {
        int cellX = body.cellX(kind);
        int cellZ = body.cellZ(kind);
        List<S> fitting = all.stream().filter(species -> survey.hasRoom(species.habitat(), kind)).toList();
        if (kind != WaterKind.ESTUARY)
            return of(seed, cellX, cellZ, kind, survey.temperature(kind), body.area(kind), realms, all, fitting);
        Set<Realm> inland = realms.at(cellX, cellZ, WaterKind.RIVER, survey.landTemperature(), all);
        Set<Realm> sea = realms.at(cellX, cellZ, WaterKind.COAST, survey.seaTemperature(), all);
        // Neither the river nor the sea ends here, so only their meeting counts for no more than it is.
        double area = body.area(WaterKind.ESTUARY) + body.area(WaterKind.RIVER) + body.area(WaterKind.COAST);
        Map<S, Double> suited = new LinkedHashMap<>();
        for (S species : fitting)
        {
            double abundance = species.habitat().abundanceInMouth(survey.landTemperature(), survey.seaTemperature(), inland, sea);
            if (abundance > 0.0 && area >= species.habitat().minArea())
                suited.put(species, abundance);
        }
        return settle(seed, cellX, cellZ, kind, suited);
    }

    /**
     * @param suited
     *            the species that could live there, each with how plentiful it is in such water
     */
    private static <S extends Inhabitant> Map<S, Double> settle(long seed, int cellX, int cellZ, WaterKind kind, Map<S, Double> suited)
    {
        Map<S, Double> community = new LinkedHashMap<>();
        for (Guild guild : Guild.values())
        {
            List<S> ranked = suited.keySet().stream().filter(species -> species.habitat().guild() == guild)
                .sorted(Comparator.<S>comparingDouble(species -> rarity(seed, cellX, cellZ, kind, species) / suited.get(species)).thenComparing(Inhabitant::id)).toList();
            List<S> present = new ArrayList<>(ranked.stream().filter(species -> rarity(seed, cellX, cellZ, kind, species) < 1.0).toList());
            // Small fish are what a water lives on, so one that could have some always does.
            if (present.isEmpty() && guild == Guild.SMALL_FISH)
                ranked.stream().min(Comparator.comparingDouble(species -> rarity(seed, cellX, cellZ, kind, species))).ifPresent(present::add);
            present = withRoom(present, guild.roomForShoals());

            double total = 0.0;
            double shoaling = 0.0;
            double uneven = 0.0;
            for (S species : present)
            {
                double chance = SeedHash.of(seed, species.id() + "/amount/" + kind, cellX, cellZ);
                // From half to one and a half times as many as usual, so no two waters are alike.
                double amount = suited.get(species) * (0.5 + chance);
                community.put(species, amount);
                total += amount;
                if (isShoaling(species))
                {
                    shoaling += amount;
                    uneven += suited.get(species) * unevenness(chance);
                }
            }
            // Only among themselves, or loners would fill a water whose shoals are all scarce.
            for (S species : present)
                if (isShoaling(species))
                    community.put(species, suited.get(species) * unevenness(SeedHash.of(seed, species.id() + "/amount/" + kind, cellX, cellZ)) * shoaling / uneven);
            for (S species : present)
                community.put(species, Math.min(community.get(species) / total, species.habitat().largestShare()));
        }
        return community;
    }

    private static boolean isShoaling(Inhabitant species)
    {
        return species.habitat().minGroup() >= SMALLEST_SHOAL;
    }

    /** Of the shoals of a water, those of one species often outnumber all others, and only then has it enough fish for a large one. */
    private static double unevenness(double chance)
    {
        return Math.pow(MOST_OF_A_SHOAL, chance);
    }

    /**
     * As many of the species as can live side by side in shoals of their usual size. The more species there are on earth, the more
     * waters differ: else each new one would take fish from the shoals of all others, until none is left that deserves the name.
     *
     * @param ranked
     *            those that come first are preferred
     * @param places
     *            how many animals these shoals may come to
     */
    private static <S extends Inhabitant> List<S> withRoom(List<S> ranked, int places)
    {
        List<S> present = new ArrayList<>();
        // Loners take little room. Were they alone, a few of them would have to fill the water, so a shoal goes first.
        ranked.stream().filter(Community::isShoaling).findFirst().ifPresent(present::add);
        double taken = present.stream().mapToDouble(Community::shoal).sum();
        for (S species : ranked)
        {
            if (present.contains(species) || !present.isEmpty() && taken + shoal(species) > places)
                continue;
            present.add(species);
            taken += shoal(species);
        }
        return present;
    }

    /** How many of a species belong together: some more than the fewest that ever do. */
    private static double shoal(Inhabitant species)
    {
        return Math.min(SHOAL_ABOVE_LEAST * species.habitat().minGroup(), species.habitat().maxGroup());
    }

    /** Below 1 if the species is present. */
    private static double rarity(long seed, int cellX, int cellZ, WaterKind kind, Inhabitant species)
    {
        return SeedHash.of(seed, species.id() + "/present/" + kind, cellX, cellZ) / species.habitat().commonness();
    }
}
