package com.wolffsmod.waterwildlife.ecology;

import java.util.Collection;
import java.util.Comparator;
import java.util.EnumMap;
import java.util.LinkedHashMap;
import java.util.Map;

/** How many animals of each species a region holds. */
public final class Stock
{
    /** Living space per animal. A river ten blocks wide and three deep holds about twenty per region. */
    private static final double BLOCKS_PER_ANIMAL = 90.0;
    /** Little food gets into a cave, so its fish are sparse. How sparse is an estimate. */
    private static final double BLOCKS_PER_ANIMAL_IN_CAVES = 270.0;
    private static final double MOST_PER_REGION = 48.0;

    private Stock()
    {}

    /** The whole numbers a region is stocked with. Species that are absent are left out. */
    public static <S extends Inhabitant> Map<S, Integer> of(long seed, int regionX, int regionZ, WaterSurvey survey, Realms realms, Collection<S> all)
    {
        int cellX = Math.floorDiv(regionX * WaterSurvey.REGION_SIZE, Community.CELL_SIZE);
        int cellZ = Math.floorDiv(regionZ * WaterSurvey.REGION_SIZE, Community.CELL_SIZE);
        // What lives in the caves below a lake takes no room from the lake.
        double inCaves = capacity(survey, WaterKind.CAVE);
        double above = -inCaves;
        for (WaterKind kind : WaterKind.values())
            above += capacity(survey, kind);

        Map<S, Double> expected = new LinkedHashMap<>();
        for (WaterKind kind : WaterKind.values())
        {
            double animals = capacity(survey, kind) * crowding(kind == WaterKind.CAVE ? inCaves : above);
            if (animals <= 0.0)
                continue;
            Map<S, Double> community = Community.of(seed, cellX, cellZ, kind, survey.temperature(kind), survey.area(kind), realms, all);
            // A cave often has a single species. A lone bottom dweller would else be so rare that the cave seems empty.
            double shared = kind == WaterKind.CAVE ? community.keySet().stream().map(species -> species.habitat().guild()).distinct().mapToDouble(Guild::share).sum() : 1.0;
            community.forEach((species, share) -> expected.merge(species, animals * species.habitat().guild().share() / shared * share, Double::sum));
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

    private static double capacity(WaterSurvey survey, WaterKind kind)
    {
        return survey.volume(kind) / (kind == WaterKind.CAVE ? BLOCKS_PER_ANIMAL_IN_CAVES : BLOCKS_PER_ANIMAL);
    }

    private static double crowding(double capacity)
    {
        return Math.min(1.0, MOST_PER_REGION / Math.max(capacity, 1.0));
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
     * gives up the same part, but none its last animal: rounded away, it would be missing at this place for
     * good. Only a guild with more species than places loses its rarest ones.
     */
    public static <S extends Inhabitant> Map<S, Integer> withinBudget(Map<S, Integer> stock, int budget)
    {
        Map<Guild, Map<S, Integer>> guilds = new EnumMap<>(Guild.class);
        stock.forEach((species, amount) -> guilds.computeIfAbsent(species.habitat().guild(), guild -> new LinkedHashMap<>()).put(species, amount));
        Map<S, Integer> limited = new LinkedHashMap<>(stock);
        // Only as many as there are, so that waters without jellyfish, giants and sharks keep all their fish.
        int onTop = guilds.entrySet().stream().filter(guild -> guild.getKey().isOnTop())
            .mapToInt(guild -> Math.min((int) Math.round(budget * guild.getKey().share()), guild.getValue().values().stream().mapToInt(Integer::intValue).sum())).sum();
        guilds.forEach((guild, amounts) -> limited.putAll(shareOut(amounts, (int) Math.round(budget * guild.share()) - (guild == Guild.SMALL_FISH ? onTop : 0))));
        return limited;
    }

    private static <S extends Inhabitant> Map<S, Integer> shareOut(Map<S, Integer> amounts, int places)
    {
        int total = amounts.values().stream().mapToInt(Integer::intValue).sum();
        if (total <= places)
            return amounts;
        double part = (double) places / total;
        Map<S, Integer> shared = new LinkedHashMap<>();
        amounts.forEach((species, amount) -> shared.put(species, amount > 0 ? Math.max(1, (int) (amount * part)) : 0));

        // The whole numbers do not add up yet. By name where two are equal, so that it does not change from visit to visit.
        Comparator<S> byDue = Comparator.<S>comparingDouble(species -> amounts.get(species) * part - shared.get(species)).thenComparing(Inhabitant::id);
        int left = places - shared.values().stream().mapToInt(Integer::intValue).sum();
        for (; left > 0; left--)
            shared.merge(shared.keySet().stream().max(byDue).orElseThrow(), 1, Integer::sum);
        for (; left < 0; left++)
        {
            boolean canSpare = shared.values().stream().anyMatch(amount -> amount > 1);
            S giver = canSpare
                ? shared.keySet().stream().filter(species -> shared.get(species) > 1).min(byDue).orElseThrow()
                : shared.keySet().stream().filter(species -> shared.get(species) > 0).min(Comparator.<S>comparingInt(amounts::get).thenComparing(Inhabitant::id)).orElseThrow();
            shared.merge(giver, -1, Integer::sum);
        }
        return shared;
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
