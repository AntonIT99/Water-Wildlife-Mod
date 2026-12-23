package com.wolffsmod.waterwildlife.ecology;

import java.util.Collection;
import java.util.EnumMap;
import java.util.LinkedHashMap;
import java.util.Map;

/** How many animals of each species a region holds. */
public final class Stock
{
    /** Living space per animal. A river ten blocks wide and three deep holds about twenty per region. */
    private static final double BLOCKS_PER_ANIMAL = 90.0;
    private static final double MOST_PER_REGION = 48.0;

    private Stock()
    {}

    /** The whole numbers a region is stocked with. Species that are absent are left out. */
    public static <S extends Inhabitant> Map<S, Integer> of(long seed, int regionX, int regionZ, WaterSurvey survey, Realms realms, Collection<S> all)
    {
        int cellX = Math.floorDiv(regionX * WaterSurvey.REGION_SIZE, Community.CELL_SIZE);
        int cellZ = Math.floorDiv(regionZ * WaterSurvey.REGION_SIZE, Community.CELL_SIZE);
        double capacity = 0.0;
        for (WaterKind kind : WaterKind.values())
            capacity += survey.volume(kind) / BLOCKS_PER_ANIMAL;
        double crowding = Math.min(1.0, MOST_PER_REGION / Math.max(capacity, 1.0));

        Map<S, Double> expected = new LinkedHashMap<>();
        for (WaterKind kind : WaterKind.values())
        {
            double animals = survey.volume(kind) / BLOCKS_PER_ANIMAL * crowding;
            if (animals > 0.0)
                Community.of(seed, cellX, cellZ, kind, survey.temperature(kind), survey.area(kind), realms, all)
                    .forEach((species, share) -> expected.merge(species, animals * species.habitat().guild().share() * share, Double::sum));
        }

        Map<S, Integer> stock = new LinkedHashMap<>();
        expected.forEach((species, amount) ->
        {
            int whole = wholeGroups(amount, species.habitat().minGroup(), SeedHash.of(seed, species.id() + "/stock", regionX, regionZ));
            if (whole > 0)
                stock.put(species, whole);
        });
        return stock;
    }

    /**
     * A water too small for a whole group on average has either one group or none. That keeps shoals
     * whole and still comes out right over many waters.
     *
     * @param chance
     *            from 0 to 1, fixed for the place
     */
    static int wholeGroups(double amount, int group, double chance)
    {
        if (amount >= group)
            return (int) Math.round(amount);
        return chance < amount / group ? group : 0;
    }

    /**
     * Cuts the stock around a player down to what the server may spend on it. Every species of a guild
     * gives up the same part, so a tight budget makes waters emptier but not poorer in species.
     */
    public static <S extends Inhabitant> Map<S, Integer> withinBudget(Map<S, Integer> stock, int budget)
    {
        Map<Guild, Integer> totals = new EnumMap<>(Guild.class);
        stock.forEach((species, amount) -> totals.merge(species.habitat().guild(), amount, Integer::sum));
        Map<S, Integer> limited = new LinkedHashMap<>();
        stock.forEach((species, amount) ->
        {
            Guild guild = species.habitat().guild();
            double part = Math.min(1.0, budget * guild.share() / totals.get(guild));
            limited.put(species, (int) Math.round(amount * part));
        });
        return limited;
    }

    /**
     * What really swims around a player. A surplus fills room that the budget leaves, but a loss counts
     * after the budget: else a large water would hide it by sending the animals that the budget left out.
     *
     * @param stock
     *            the usual stock of all regions around the player
     * @param levels
     *            the level of each species, on average over these regions
     */
    public static <S extends Inhabitant> Map<S, Integer> around(Map<S, Integer> stock, Map<S, Double> levels, int budget)
    {
        Map<S, Integer> most = new LinkedHashMap<>();
        stock.forEach((species, amount) -> most.put(species, (int) Math.round(amount * Math.max(1.0, levels.getOrDefault(species, 1.0)))));
        Map<S, Integer> limited = withinBudget(most, budget);
        limited.replaceAll((species, amount) -> (int) Math.round(amount * Math.min(1.0, levels.getOrDefault(species, 1.0))));
        return limited;
    }
}
