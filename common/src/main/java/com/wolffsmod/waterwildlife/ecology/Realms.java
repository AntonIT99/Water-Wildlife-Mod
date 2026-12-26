package com.wolffsmod.waterwildlife.ecology;

import com.wolffsmod.waterwildlife.ecology.Landscape.Zone;
import org.jetbrains.annotations.Nullable;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Comparator;
import java.util.Deque;
import java.util.EnumSet;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.stream.Stream;

/**
 * Which part of the real world a water takes its species from, so that fish that never meet do not share a lake.
 *
 * <p>
 * The world is divided into areas with irregular borders. In each of them the seed puts the realms in an order,
 * separately for each of the {@link Waters}. Where the {@link Landscape} is known, the borders are drawn to where it changes, and
 * neighbouring areas of one zone may join, so that wide uniform country has large regions and varied country small ones.
 *
 * @param areaSize
 *            how large the areas are on average before they join, in blocks. With 0, every species lives wherever its habitat is
 * @param chosen
 *            what goes before the seed
 * @param landscape
 *            what the borders follow
 */
public record Realms(long seed, int areaSize, Chosen chosen, Landscape landscape)
{
    public static final Realms MIXED = new Realms(0L, 0, Chosen.NOTHING, Landscape.UNKNOWN);
    /** A small fish of which fewer keep together would be too lonely as the only one in a water. */
    private static final int SMALLEST_SHOAL = 4;
    /** How far the middle of an area may lie from that of its square, as a part of the square's side. */
    private static final double JITTER = 0.35;
    /**
     * How much farther away an area of another zone counts, as a part of the square's side. So no area is stretched beyond that. In vanilla's
     * worlds three of four places where zones meet are borders then. More would mostly add tiny regions, and needs a wider search.
     */
    private static final double OTHER_ZONE = 0.7;
    /** In squares. Nothing farther off can be the nearest, even if all that is nearer lies in other zones. */
    private static final int SEARCHED = 2;
    /** The part of the areas that others beside them join. */
    private static final double LEADERS = 0.25;

    /** Realms that someone has decided on for single cells of {@link Community#CELL_SIZE}. */
    @FunctionalInterface
    public interface Chosen
    {
        Chosen NOTHING = (cellX, cellZ, waters) -> null;

        /** Null if it is left to the seed. */
        @Nullable
        Realm at(int cellX, int cellZ, Waters waters);
    }

    /** With borders that do not follow the landscape. */
    public Realms(long seed, int areaSize, Chosen chosen)
    {
        this(seed, areaSize, chosen, Landscape.UNKNOWN);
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
        Realms seeded = new Realms(this.seed, this.areaSize, Chosen.NOTHING, this.landscape);
        double onLand = landBeside(temperature);
        List<Habitat> rivers = all.stream().map(Inhabitant::habitat).filter(habitat -> habitat.suits(WaterKind.RIVER, onLand)).toList();
        Set<Realm> shores = settled(seeded.order(cellX, cellZ, Waters.INLAND), Waters.INLAND, onLand, rivers).stream().findFirst().map(land -> land.shores(temperature)).orElse(Set.of());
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

    /**
     * All cells of the same area as this one that hang together with it.
     *
     * @param most
     *            stops when there are more, and returns one more than that
     */
    public Set<Cell> cellsAround(int cellX, int cellZ, int most)
    {
        Area area = area(cellX, cellZ);
        Cell first = new Cell(cellX, cellZ);
        Set<Cell> found = new LinkedHashSet<>(Set.of(first));
        Set<Cell> beyond = new HashSet<>();
        Deque<Cell> open = new ArrayDeque<>(List.of(first));
        while (!open.isEmpty())
        {
            Cell cell = open.remove();
            for (int x = cell.x - 1; x <= cell.x + 1; x++)
            {
                for (int z = cell.z - 1; z <= cell.z + 1; z++)
                {
                    Cell next = new Cell(x, z);
                    if (found.contains(next) || beyond.contains(next))
                        continue;
                    if (!area(x, z).equals(area))
                    {
                        beyond.add(next);
                        continue;
                    }
                    found.add(next);
                    if (found.size() > most)
                        return found;
                    open.add(next);
                }
            }
        }
        return found;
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

    /** Of {@link Community#CELL_SIZE}. */
    public record Cell(int x, int z)
    {}

    private record Area(int x, int z)
    {}

    private record Candidate(Area area, double distance)
    {}

    /** Whole cells belong to one, so that no lake is cut in two more often than already. */
    private Area area(int cellX, int cellZ)
    {
        Area nearest = nearest(cellX, cellZ);
        return isLeader(nearest) ? nearest : leaderBeside(nearest);
    }

    /** The area whose middle is nearest, where one in another zone counts as farther away. */
    private Area nearest(int cellX, int cellZ)
    {
        double x = (cellX + 0.5) * Community.CELL_SIZE / this.areaSize;
        double z = (cellZ + 0.5) * Community.CELL_SIZE / this.areaSize;
        List<Candidate> candidates = new ArrayList<>();
        for (int areaX = (int) Math.floor(x) - SEARCHED; areaX <= (int) Math.floor(x) + SEARCHED; areaX++)
            for (int areaZ = (int) Math.floor(z) - SEARCHED; areaZ <= (int) Math.floor(z) + SEARCHED; areaZ++)
                candidates.add(new Candidate(new Area(areaX, areaZ), Math.hypot(middleX(areaX, areaZ) - x, middleZ(areaX, areaZ) - z)));
        candidates.sort(Comparator.comparingDouble(Candidate::distance));

        Zone zone = this.landscape.at(cellX, cellZ);
        Candidate best = candidates.get(0);
        if (zone == null)
            return best.area;
        double least = Double.MAX_VALUE;
        for (Candidate candidate : candidates)
        {
            // Asking for a zone is what costs time, so not for those that could not win anyway.
            if (candidate.distance >= least)
                break;
            Zone other = zone(candidate.area);
            double distance = candidate.distance + (other == null || other == zone ? 0.0 : OTHER_ZONE);
            if (distance < least)
            {
                best = candidate;
                least = distance;
            }
        }
        return best.area;
    }

    private boolean isLeader(Area area)
    {
        return SeedHash.of(this.seed, "realm/leader", area.x, area.z) < LEADERS;
    }

    /**
     * The nearest leader next to an area and in its zone, or the area itself if there is none. Leaders themselves join nobody, so no chain of
     * areas ever crosses half the world.
     */
    private Area leaderBeside(Area area)
    {
        Zone zone = zone(area);
        if (zone == null)
            return area;
        double x = middleX(area.x, area.z);
        double z = middleZ(area.x, area.z);
        return Stream.of(new Area(area.x - 1, area.z), new Area(area.x + 1, area.z), new Area(area.x, area.z - 1), new Area(area.x, area.z + 1)).filter(other -> isLeader(other) && zone(other) == zone)
            .min(Comparator.comparingDouble(other -> Math.hypot(middleX(other.x, other.z) - x, middleZ(other.x, other.z) - z))).orElse(area);
    }

    /** That of its middle. */
    @Nullable
    private Zone zone(Area area)
    {
        return this.landscape.at(cell(middleX(area.x, area.z)), cell(middleZ(area.x, area.z)));
    }

    private int cell(double middle)
    {
        return (int) Math.floor(middle * this.areaSize / Community.CELL_SIZE);
    }

    private double middleX(int areaX, int areaZ)
    {
        return middle("realm/x", areaX, areaX, areaZ);
    }

    private double middleZ(int areaX, int areaZ)
    {
        return middle("realm/z", areaZ, areaX, areaZ);
    }

    private double middle(String axis, int square, int areaX, int areaZ)
    {
        return square + 0.5 + JITTER * (2.0 * SeedHash.of(this.seed, axis, areaX, areaZ) - 1.0);
    }
}
