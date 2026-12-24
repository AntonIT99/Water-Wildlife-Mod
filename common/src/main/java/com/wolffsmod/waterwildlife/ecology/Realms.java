package com.wolffsmod.waterwildlife.ecology;

import org.jetbrains.annotations.Nullable;

import java.util.Arrays;
import java.util.Collection;
import java.util.Comparator;
import java.util.EnumSet;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

/**
 * Which part of the real world a water takes its species from, so that fish that never meet do not share a lake.
 *
 * <p>
 * The world is divided into areas with irregular borders. In each of them the seed puts the realms in an order,
 * separately for each of the {@link Waters}.
 *
 * @param areaSize
 *            how large the areas are on average, in blocks. With 0, every species lives wherever its habitat is
 * @param chosen
 *            what goes before the seed
 */
public record Realms(long seed, int areaSize, Chosen chosen)
{
    public static final Realms MIXED = new Realms(0L, 0, Chosen.NOTHING);
    /** A small fish of which fewer keep together would be too lonely as the only one in a water. */
    private static final int SMALLEST_SHOAL = 4;
    /** How far the middle of an area may lie from that of its square, as a part of the square's side. */
    private static final double JITTER = 0.35;

    /** Realms that someone has decided on for single cells of {@link Community#CELL_SIZE}. */
    @FunctionalInterface
    public interface Chosen
    {
        Chosen NOTHING = (cellX, cellZ, waters) -> null;

        /** Null if it is left to the seed. */
        @Nullable
        Realm at(int cellX, int cellZ, Waters waters);
    }

    @FunctionalInterface
    public interface CellConsumer
    {
        void accept(int cellX, int cellZ);
    }

    public boolean isMixed()
    {
        return this.areaSize <= 0;
    }

    /**
     * The realms a water takes its species from. The first in the order is its own; others help out only as long as
     * the water lacks a shoal of small fish or a predator, those {@link Realm#isNear near} its own before the rest. So no
     * water is empty because nothing is known of its realm yet, and every species lives somewhere. In that order, unless
     * regions are {@link #isMixed() mixed}. Caves never borrow: their few species are found nowhere else, and most have no
     * predator among them.
     */
    public Set<Realm> at(int cellX, int cellZ, WaterKind water, double temperature, Collection<? extends Inhabitant> all)
    {
        if (isMixed())
            return EnumSet.allOf(Realm.class);
        // The fresh half of a river mouth. Its other half is a coast.
        WaterKind kind = water == WaterKind.ESTUARY ? WaterKind.RIVER : water;
        List<Habitat> suited = all.stream().map(Inhabitant::habitat).filter(habitat -> habitat.suits(kind, temperature)).toList();
        Set<Realm> realms = new LinkedHashSet<>();
        Waters waters = Waters.of(kind);
        List<Realm> settled = settled(waters == Waters.SEA ? seaOrder(cellX, cellZ, temperature, all) : order(cellX, cellZ, waters), waters, temperature, suited);
        for (Realm realm : nearestFirst(settled))
        {
            realms.add(realm);
            if (waters == Waters.CAVE)
                break;
            List<Habitat> present = suited.stream().filter(habitat -> habitat.isNativeTo(realms)).toList();
            if (present.stream().anyMatch(Realms::isShoalOfSmallFish) && present.stream().anyMatch(habitat -> habitat.guild() == Guild.PREDATOR))
                break;
        }
        return realms;
    }

    /** Those of the realms that have species of their own for such a water. */
    private static List<Realm> settled(List<Realm> order, Waters waters, double temperature, List<Habitat> suited)
    {
        // A species of rivers and coasts names both, and must not turn a river into a piece of its ocean.
        // Nor does it make a region of rivers alone: the mullet of all continents would open some where nothing else lives.
        return order.stream().filter(realm -> waters.canBelongTo(realm) && realm.has(temperature) && suited.stream().anyMatch(habitat -> habitat.realms().contains(realm) && !visits(habitat, waters)))
            .toList();
    }

    /**
     * The seas in the order in which they come into question: first those on whose shores the land of this area really lies, so that a river
     * of Europe does not end in the Indian Ocean. The seed decides between them. It goes by the land the seed
     * wants, not by one that an operator has chosen, for that choice is meant for the rivers alone.
     */
    private List<Realm> seaOrder(int cellX, int cellZ, double temperature, Collection<? extends Inhabitant> all)
    {
        Realms seeded = new Realms(this.seed, this.areaSize, Chosen.NOTHING);
        double onLand = landBeside(temperature);
        List<Habitat> rivers = all.stream().map(Inhabitant::habitat).filter(habitat -> habitat.suits(WaterKind.RIVER, onLand)).toList();
        Set<Realm> shores = settled(seeded.order(cellX, cellZ, Waters.INLAND), Waters.INLAND, onLand, rivers).stream().findFirst().map(Realm::shores).orElse(Set.of());
        Realm first = this.chosen.at(cellX, cellZ, Waters.SEA);
        return order(cellX, cellZ, Waters.SEA).stream().sorted(Comparator.comparingInt(realm -> realm == first ? 0 : shores.contains(realm) ? 1 : 2)).toList();
    }

    /** The climate of the land beside a sea. Nobody can ask for the real one far from any coast, and all of a sea has to belong together. */
    private static double landBeside(double seaTemperature)
    {
        if (seaTemperature <= 0.25)
            return 0.25;
        return seaTemperature <= 0.6 ? 0.8 : seaTemperature <= 0.9 ? 0.95 : 1.3;
    }

    private static List<Realm> nearestFirst(List<Realm> order)
    {
        return order.stream().sorted(Comparator.comparingInt(realm -> realm == order.get(0) ? 0 : realm.isNear(order.get(0)) ? 1 : 2)).toList();
    }

    private List<Realm> order(int cellX, int cellZ, Waters waters)
    {
        Area area = area(cellX, cellZ);
        Realm first = this.chosen.at(cellX, cellZ, waters);
        return Arrays.stream(Realm.values()).sorted(Comparator.comparingDouble(realm -> realm == first ? -1.0 : SeedHash.of(this.seed, "realm/" + waters.name() + "/" + realm.key(), area.x, area.z)))
            .toList();
    }

    /** Goes through all cells that belong to the same area as this one. */
    public void forEachCellOfArea(int cellX, int cellZ, CellConsumer consumer)
    {
        Area area = area(cellX, cellZ);
        int reach = 2 * this.areaSize / Community.CELL_SIZE + 1;
        for (int x = cellX - reach; x <= cellX + reach; x++)
            for (int z = cellZ - reach; z <= cellZ + reach; z++)
                if (area(x, z).equals(area))
                    consumer.accept(x, z);
    }

    /** Whether a species of the sea only comes into these inland waters. One that lives in lakes too is at home there. */
    private static boolean visits(Habitat habitat, Waters waters)
    {
        return waters != Waters.SEA && habitat.realms().stream().anyMatch(Realm::isSea) && !habitat.abundance().containsKey(WaterKind.STILL);
    }

    private static boolean isShoalOfSmallFish(Habitat habitat)
    {
        return habitat.guild() == Guild.SMALL_FISH && habitat.maxGroup() >= SMALLEST_SHOAL;
    }

    private record Area(int x, int z)
    {}

    /** The area whose middle is nearest. Whole cells belong to one, so that no lake is cut in two more often than already. */
    private Area area(int cellX, int cellZ)
    {
        double x = (cellX + 0.5) * Community.CELL_SIZE / this.areaSize;
        double z = (cellZ + 0.5) * Community.CELL_SIZE / this.areaSize;
        Area nearest = null;
        double least = Double.MAX_VALUE;
        for (int areaX = (int) Math.floor(x) - 1; areaX <= (int) Math.floor(x) + 1; areaX++)
        {
            for (int areaZ = (int) Math.floor(z) - 1; areaZ <= (int) Math.floor(z) + 1; areaZ++)
            {
                double distance = Math.hypot(middle("realm/x", areaX, areaX, areaZ) - x, middle("realm/z", areaZ, areaX, areaZ) - z);
                if (distance < least)
                {
                    nearest = new Area(areaX, areaZ);
                    least = distance;
                }
            }
        }
        return nearest;
    }

    private double middle(String axis, int square, int areaX, int areaZ)
    {
        return square + 0.5 + JITTER * (2.0 * SeedHash.of(this.seed, axis, areaX, areaZ) - 1.0);
    }
}
