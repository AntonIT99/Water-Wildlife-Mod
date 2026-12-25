package com.wolffsmod.waterwildlife.ecology;

import java.util.Collection;
import java.util.Comparator;
import java.util.EnumMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.ToDoubleFunction;
import java.util.function.ToIntFunction;

/** How many animals of each species a region holds. */
public final class Stock
{
    /** Living space per animal. A river ten blocks wide and three deep holds about thirty per region. */
    private static final double BLOCKS_PER_ANIMAL = 60.0;
    /** Little food gets into a cave, so its fish are sparse. How sparse is an estimate. */
    private static final double BLOCKS_PER_ANIMAL_IN_CAVES = 270.0;
    private static final double MOST_PER_REGION = 72.0;
    private static final double MOST_PER_REGION_IN_CAVES = 48.0;
    /** A single patch is enough for a shoal to gather at. Both numbers are estimates. */
    private static final double ENOUGH_GROUND = 0.03;
    private static final double WITHOUT_GROUND = 0.4;

    private Stock()
    {}

    /** As if there were no water around the region, and at a time when no fish climbs the rivers more than usual. */
    static <S extends Inhabitant> Map<S, Integer> of(long seed, int regionX, int regionZ, WaterSurvey survey, Realms realms, Collection<S> all)
    {
        return of(seed, regionX, regionZ, survey, communities(seed, WaterBody.alone(regionX, regionZ, survey), survey, run -> 1.0, realms, all));
    }

    /**
     * What lives in each kind of water of a region, and how much of its guild each species makes up there: as {@link Community} says, but fitted to the
     * bottom of this region and to the time.
     *
     * @param runs
     *            how strong each run is at present, 1 for the usual number
     */
    public static <S extends Inhabitant> Map<WaterKind, Map<S, Double>> communities(long seed, WaterBody body, WaterSurvey survey, ToDoubleFunction<Run> runs, Realms realms, Collection<S> all)
    {
        Map<WaterKind, Map<S, Double>> communities = new EnumMap<>(WaterKind.class);
        for (WaterKind kind : WaterKind.values())
        {
            if (survey.area(kind) <= 0.0)
                continue;
            Map<S, Double> community = overLikedGround(Community.of(seed, body, kind, survey, realms, all), survey, kind);
            if (kind == WaterKind.RIVER || kind == WaterKind.ESTUARY)
                community.replaceAll((species, share) -> share * runs.applyAsDouble(species.habitat().run()));
            communities.put(kind, community);
        }
        return communities;
    }

    /** The whole numbers a region is stocked with. Species that are absent are left out. */
    public static <S extends Inhabitant> Map<S, Integer> of(long seed, int regionX, int regionZ, WaterSurvey survey, Map<WaterKind, Map<S, Double>> communities)
    {
        // What lives in the caves below a lake takes no room from the lake.
        double inCaves = capacity(survey, WaterKind.CAVE);
        double above = -inCaves;
        for (WaterKind kind : WaterKind.values())
            above += capacity(survey, kind);

        Map<S, Double> expected = new LinkedHashMap<>();
        double crowdedAbove = crowding(above, MOST_PER_REGION);
        communities.forEach((kind, community) ->
        {
            double animals = capacity(survey, kind) * (kind == WaterKind.CAVE ? crowding(inCaves, MOST_PER_REGION_IN_CAVES) : crowdedAbove);
            // A cave often has a single species. A lone bottom dweller would else be so rare that the cave seems empty.
            double shared = kind == WaterKind.CAVE ? community.keySet().stream().map(species -> species.habitat().guild()).distinct().mapToDouble(Guild::share).sum() : 1.0;
            community.forEach((species, share) -> expected.merge(species, animals * species.habitat().guild().share() / shared * share, Double::sum));
        });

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
     * Those that find no ground they like leave most of their room to the others of their guild. If all of them find none, nothing changes: a sea
     * without reefs is not empty.
     */
    private static <S extends Inhabitant> Map<S, Double> overLikedGround(Map<S, Double> community, WaterSurvey survey, WaterKind kind)
    {
        Map<Guild, Double> before = new EnumMap<>(Guild.class);
        Map<Guild, Double> after = new EnumMap<>(Guild.class);
        Map<S, Double> settled = new LinkedHashMap<>();
        community.forEach((species, share) ->
        {
            Guild guild = species.habitat().guild();
            double part = share * (survey.liked(species.habitat(), kind) >= ENOUGH_GROUND ? 1.0 : WITHOUT_GROUND);
            settled.put(species, part);
            before.merge(guild, share, Double::sum);
            after.merge(guild, part, Double::sum);
        });
        settled.replaceAll((species, part) ->
        {
            Guild guild = species.habitat().guild();
            return Math.min(part * before.get(guild) / after.get(guild), species.habitat().largestShare());
        });
        return settled;
    }

    private static double capacity(WaterSurvey survey, WaterKind kind)
    {
        return survey.volume(kind) / (kind == WaterKind.CAVE ? BLOCKS_PER_ANIMAL_IN_CAVES : BLOCKS_PER_ANIMAL);
    }

    private static double crowding(double capacity, double most)
    {
        return Math.min(1.0, most / Math.max(capacity, 1.0));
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
     * gives up the same part, but none so much that no whole shoal is left. If there is no room for a shoal of
     * each, the species farthest away are left out: whoever swims to them finds them.
     *
     * @param distances
     *            how far away the nearest water with each species is; 0 if missing
     */
    public static <S extends Inhabitant> Map<S, Integer> withinLimits(Map<S, Integer> stock, Map<S, Double> distances, ToIntFunction<Guild> limits)
    {
        Map<Guild, Map<S, Integer>> guilds = new EnumMap<>(Guild.class);
        stock.forEach((species, amount) -> guilds.computeIfAbsent(species.habitat().guild(), guild -> new LinkedHashMap<>()).put(species, amount));
        Map<S, Integer> limited = new LinkedHashMap<>(stock);
        guilds.forEach((guild, amounts) -> limited.putAll(shareOut(amounts, distances, limits.applyAsInt(guild))));
        return limited;
    }

    private static <S extends Inhabitant> Map<S, Integer> shareOut(Map<S, Integer> amounts, Map<S, Double> distances, int places)
    {
        int total = amounts.values().stream().mapToInt(Integer::intValue).sum();
        if (total <= places)
            return amounts;
        // By name where two are equal, so that it does not change from visit to visit.
        List<S> nearest = amounts.keySet().stream()
            .sorted(Comparator.<S>comparingDouble(species -> distances.getOrDefault(species, 0.0)).thenComparing(Comparator.<S>comparingInt(amounts::get).reversed()).thenComparing(Inhabitant::id))
            .toList();
        Map<S, Integer> fewest = new LinkedHashMap<>();
        int taken = 0;
        for (S species : nearest)
        {
            int shoal = Math.min(species.habitat().minGroup(), amounts.get(species));
            if (taken + shoal > places && taken > 0)
                continue;
            // Under a very low limit, not even the first shoal is whole.
            fewest.put(species, Math.min(shoal, places));
            taken += Math.min(shoal, places);
        }

        int present = fewest.keySet().stream().mapToInt(amounts::get).sum();
        double part = Math.min(1.0, (double) places / present);
        Map<S, Integer> shared = new LinkedHashMap<>();
        amounts.forEach((species, amount) -> shared.put(species, fewest.containsKey(species) ? Math.max(fewest.get(species), (int) (amount * part)) : 0));

        // The whole numbers do not add up yet.
        Comparator<S> byDue = Comparator.<S>comparingDouble(species -> amounts.get(species) * part - shared.get(species)).thenComparing(Inhabitant::id);
        int left = Math.min(places, present) - shared.values().stream().mapToInt(Integer::intValue).sum();
        for (; left > 0; left--)
            shared.merge(fewest.keySet().stream().filter(species -> shared.get(species) < amounts.get(species)).max(byDue).orElseThrow(), 1, Integer::sum);
        for (; left < 0; left++)
            shared.merge(fewest.keySet().stream().filter(species -> shared.get(species) > fewest.get(species)).min(byDue).orElseThrow(), -1, Integer::sum);
        return shared;
    }

    /**
     * What really swims around a player. A surplus fills room that the limits leave, but a loss counts
     * after them: else a large water would hide it by sending the animals that the limits left out.
     *
     * @param stock
     *            the usual stock of all regions around the player
     * @param levels
     *            the level of each species, on average over these regions
     * @param distances
     *            how far away the nearest of these regions with each species is
     * @param limits
     *            the most animals of each guild
     */
    public static <S extends Inhabitant> Map<S, Integer> around(Map<S, Integer> stock, Map<S, Double> levels, Map<S, Double> distances, ToIntFunction<Guild> limits)
    {
        Map<S, Integer> most = new LinkedHashMap<>();
        stock.forEach((species, amount) -> most.put(species, (int) Math.round(amount * Math.max(1.0, levels.getOrDefault(species, 1.0)))));
        Map<S, Integer> limited = withinLimits(most, distances, limits);
        limited.replaceAll((species, amount) -> (int) Math.round(amount * Math.min(1.0, levels.getOrDefault(species, 1.0))));
        return limited;
    }
}
