package com.wolffsmod.waterwildlife.ecology;

import org.jetbrains.annotations.Nullable;

import java.util.ArrayDeque;
import java.util.Deque;
import java.util.EnumMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * The water of one region as a part of the whole that it belongs to. A region is only 64 blocks wide, so the edge of a large lake
 * looks like a pond in it, and a lake across the border of two cells would have two communities.
 *
 * @param cellX
 *            the cell of {@link Community#CELL_SIZE} the region lies in
 * @param lakeX
 *            the cell from which its still water takes its species, the same for the whole lake
 * @param areas
 *            surface of each kind of water with what it continues as in the regions around, in blocks
 */
public record WaterBody(int cellX, int cellZ, int lakeX, int lakeZ, Map<WaterKind, Double> areas)
{
    /** No species asks for more, so there is no need to follow a water any farther. */
    private static final double LARGE_ENOUGH = WaterSurvey.REGION_SIZE * WaterSurvey.REGION_SIZE;
    /** How many regions away a water is followed at most. */
    public static final int FARTHEST = 4;

    public record Region(int x, int z)
    {
        public int cellX()
        {
            return Math.floorDiv(this.x * WaterSurvey.REGION_SIZE, Community.CELL_SIZE);
        }

        public int cellZ()
        {
            return Math.floorDiv(this.z * WaterSurvey.REGION_SIZE, Community.CELL_SIZE);
        }
    }

    @FunctionalInterface
    public interface Surveys
    {
        /** Null if nothing is known of this region yet. */
        @Nullable
        WaterSurvey at(int regionX, int regionZ);
    }

    /** As if there were nothing around the region. */
    public static WaterBody alone(int regionX, int regionZ, WaterSurvey survey)
    {
        Region region = new Region(regionX, regionZ);
        return of(region, region.cellX(), region.cellZ(), (x, z) -> x == regionX && z == regionZ ? survey : null);
    }

    public static WaterBody of(Region region, int lakeX, int lakeZ, Surveys surveys)
    {
        Map<WaterKind, Double> areas = new EnumMap<>(WaterKind.class);
        WaterSurvey here = surveys.at(region.x, region.z);
        for (WaterKind kind : WaterKind.values())
            if (here != null && here.area(kind) > 0.0)
                areas.put(kind, kind == WaterKind.CAVE ? here.area(kind) : area(region, kind, surveys));
        return new WaterBody(region.cellX(), region.cellZ(), lakeX, lakeZ, areas);
    }

    public double area(WaterKind kind)
    {
        return this.areas.getOrDefault(kind, 0.0);
    }

    public int cellX(WaterKind kind)
    {
        return kind == WaterKind.STILL ? this.lakeX : this.cellX;
    }

    public int cellZ(WaterKind kind)
    {
        return kind == WaterKind.STILL ? this.lakeZ : this.cellZ;
    }

    private static double area(Region from, WaterKind kind, Surveys surveys)
    {
        double area = 0.0;
        for (Region region : follow(from, kind, surveys, LARGE_ENOUGH))
            area += surveys.at(region.x, region.z).area(kind);
        return area;
    }

    /** All regions this lake reaches, nearest first and as far as they are known. Empty without still water. */
    public static Set<Region> lake(Region from, Surveys surveys)
    {
        return follow(from, WaterKind.STILL, surveys, Double.MAX_VALUE);
    }

    private static Set<Region> follow(Region from, WaterKind kind, Surveys surveys, double enough)
    {
        Set<Region> found = new LinkedHashSet<>();
        WaterSurvey first = surveys.at(from.x, from.z);
        if (first == null || first.area(kind) <= 0.0)
            return found;
        Deque<Region> open = new ArrayDeque<>();
        open.add(from);
        found.add(from);
        double area = first.area(kind);
        while (!open.isEmpty() && area < enough)
        {
            Region region = open.remove();
            for (Region next : new Region[]{new Region(region.x - 1, region.z), new Region(region.x + 1, region.z), new Region(region.x, region.z - 1), new Region(region.x, region.z + 1)})
            {
                if (found.contains(next) || Math.abs(next.x - from.x) > FARTHEST || Math.abs(next.z - from.z) > FARTHEST)
                    continue;
                WaterSurvey survey = surveys.at(next.x, next.z);
                if (survey == null || !touch(edge(surveys.at(region.x, region.z), next, kind), edge(survey, region, kind), kind))
                    continue;
                found.add(next);
                open.add(next);
                area += survey.area(kind);
            }
        }
        return found;
    }

    /** Whether two regions side by side share a water: some of their columns are next to each other, and equally high if it stands still. */
    private static boolean touch(List<WaterSurvey.Column> some, List<WaterSurvey.Column> others, WaterKind kind)
    {
        return some.stream().anyMatch(one -> others.stream()
            .anyMatch(other -> Math.abs(one.x() - other.x()) + Math.abs(one.z() - other.z()) == WaterSurvey.STEP && (kind != WaterKind.STILL || one.surface() == other.surface())));
    }

    /** The columns on the side that faces another region. */
    private static List<WaterSurvey.Column> edge(WaterSurvey survey, Region other, WaterKind kind)
    {
        return survey.columns().stream().filter(column -> column.kind() == kind && distance(column.x(), other.x) <= WaterSurvey.STEP && distance(column.z(), other.z) <= WaterSurvey.STEP).toList();
    }

    /** From a coordinate to the nearest one of a region. */
    private static int distance(int coordinate, int region)
    {
        int from = region * WaterSurvey.REGION_SIZE;
        return Math.max(0, Math.max(from - coordinate, coordinate - (from + WaterSurvey.REGION_SIZE - 1)));
    }
}
