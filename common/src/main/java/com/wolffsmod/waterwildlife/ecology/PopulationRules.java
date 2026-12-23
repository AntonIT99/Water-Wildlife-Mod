package com.wolffsmod.waterwildlife.ecology;

import java.util.Collection;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * How the species of a region lose animals and recover.
 *
 * <p>
 * Each species has a level: 1 is what the region usually holds, 0 is none. Hunting is part of what is
 * usual. So an eaten fish changes nothing, and only a shortage of hunters or of prey is felt by the other.
 *
 * @param fishPerVisibleFish
 *            how many animals each one stands for that swims around a player
 * @param lowestLevel
 *            what no loss brings a species below
 * @param recoverySpeed
 *            multiplies everything that time does, 0 stops it
 * @param predatorInfluence
 *            how strongly hunters and prey depend on each other, 0 for not at all
 * @param speciesCanDieOut
 *            whether a species can be lost for good, whatever the lowest level says
 */
public record PopulationRules(double fishPerVisibleFish, double lowestLevel, double recoverySpeed, double predatorInfluence, boolean speciesCanDieOut)
{
    /** Growth per day of a species of 100 g while there is plenty of room. Lighter ones grow faster, by the power below. */
    private static final double GROWTH = 1.2;
    private static final double GROWTH_EXPONENT = -0.25;
    private static final double REFERENCE_KILOGRAMS = 0.1;
    /** What moves in from elsewhere each day, as a share of what is missing. An empty water needs it to start again. */
    private static final double NEWCOMERS = 0.06;
    /** Share of a surplus that is gone after a day. Hungry hunters leave slowly. */
    private static final double DECLINE = 0.3;
    /** What a complete lack of hunters adds to their prey, and a complete lack of prey takes from its hunters. */
    private static final double SURPLUS_WITHOUT_HUNTERS = 0.3;
    private static final double LOSS_WITHOUT_PREY = 0.6;
    private static final double FEWEST_HUNTERS = 0.1;
    /** Closer to the usual number than this is as good as there. Far below the share of a single animal. */
    private static final double AS_USUAL = 1.0e-4;
    private static final double STEP_DAYS = 0.05;
    /** By then every water is back to normal, however long it was left alone. */
    static final double LONGEST_DAYS = 60.0;

    /**
     * The level after one animal is taken away.
     *
     * @param stock
     *            how many swim in the region when the level is 1
     */
    public double afterLoss(double level, int stock)
    {
        double all = this.fishPerVisibleFish * stock;
        double left = level - 1.0 / all;
        if (this.speciesCanDieOut)
            return left * all < 1.0 ? 0.0 : left;
        // A higher limit set later must not bring any back at once.
        return Math.max(left, Math.min(level, this.lowestLevel));
    }

    /**
     * The levels some days later. Species that are missing in the map are at 1, and those that have
     * returned to it are left out of the result.
     *
     * @param stock
     *            the animals of the region when all levels are 1
     */
    public <S extends Inhabitant> Map<String, Double> afterDays(Map<String, Double> levels, double days, Map<S, Integer> stock, Collection<S> all)
    {
        double left = Math.min(days * this.recoverySpeed, LONGEST_DAYS);
        // Those without a stock here can have been caught all the same, on their way through.
        List<S> species = all.stream().filter(one -> stock.containsKey(one) || levels.containsKey(one.id())).toList();
        Map<S, Double> now = new LinkedHashMap<>();
        species.forEach(one -> now.put(one, levels.getOrDefault(one.id(), 1.0)));
        for (; left > 0.0 && now.values().stream().anyMatch(level -> !isAsUsual(level)); left -= STEP_DAYS)
        {
            double step = Math.min(left, STEP_DAYS);
            Map<S, Double> before = Map.copyOf(now);
            now.replaceAll((one, level) -> Math.max(0.0, level + step * changePerDay(one, level, capacity(one, before, stock))));
        }
        Map<String, Double> unusual = new LinkedHashMap<>();
        now.forEach((one, level) ->
        {
            if (!isAsUsual(level))
                unusual.put(one.id(), level);
        });
        return unusual;
    }

    private static boolean isAsUsual(double level)
    {
        return Math.abs(level - 1.0) < AS_USUAL;
    }

    private double changePerDay(Inhabitant species, double level, double capacity)
    {
        if (level <= 0.0 && this.speciesCanDieOut)
            return 0.0;
        if (level > capacity)
            return DECLINE * (capacity - level);
        double growth = GROWTH * Math.pow(species.kilograms() / REFERENCE_KILOGRAMS, GROWTH_EXPONENT);
        return growth * level * (1.0 - level / capacity) + NEWCOMERS * (capacity - level);
    }

    /** The level a species tends to, given what is there of its hunters and of its prey. */
    private <S extends Inhabitant> double capacity(S species, Map<S, Double> levels, Map<S, Integer> stock)
    {
        double withoutHunters = 1.0 - average(levels, stock, stock.keySet().stream().filter(other -> other.hunts(species)).toList());
        double withoutPrey = 1.0 - average(levels, stock, stock.keySet().stream().filter(species::hunts).toList());
        return Math.max(FEWEST_HUNTERS, 1.0 + this.predatorInfluence * (SURPLUS_WITHOUT_HUNTERS * withoutHunters - LOSS_WITHOUT_PREY * withoutPrey));
    }

    /** At most 1, for more hunters or prey than usual make no difference. */
    private static <S extends Inhabitant> double average(Map<S, Double> levels, Map<S, Integer> stock, List<S> some)
    {
        double total = some.stream().mapToInt(stock::get).sum();
        return total == 0.0 ? 1.0 : Math.min(1.0, some.stream().mapToDouble(one -> stock.get(one) * levels.getOrDefault(one, 1.0)).sum() / total);
    }

    /** Whether nothing of these levels is worth remembering after so many days, as every one is back to 1 by then. */
    public boolean isForgotten(Map<String, Double> levels, double days)
    {
        return days * this.recoverySpeed >= LONGEST_DAYS && !(this.speciesCanDieOut && levels.containsValue(0.0));
    }
}
