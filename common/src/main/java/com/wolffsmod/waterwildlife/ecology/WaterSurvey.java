package com.wolffsmod.waterwildlife.ecology;

import org.jetbrains.annotations.Nullable;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * The water of one region of 64 by 64 blocks, known from columns {@link #STEP} blocks apart.
 *
 * @param columns
 *            the columns that hold water, and one more for each pool in a cave below them
 * @param landTemperature
 *            climate of the land around, which fresh water follows
 * @param seaTemperature
 *            temperature of the sea, on the same scale
 */
public record WaterSurvey(List<Column> columns, double landTemperature, double seaTemperature)
{
    public static final int REGION_SIZE = 64;
    /** Close enough together that a narrow river is not missed. */
    public static final int STEP = 4;
    /** Life thins out with depth, so deeper water holds no more than this many blocks of it. */
    private static final int COUNTED_DEPTH = 12;
    private static final int NEAR = 2 * STEP;

    /** The width of the river's last stretch and of the coast before it whose waters mix. An estimate that fits the short rivers of the game. */
    private static final int MOUTH = 48;

    public WaterSurvey
    {
        columns = joinToMainWater(columns);
    }

    /**
     * The same water with the mouths of its rivers.
     *
     * @param sea
     *            places in the sea around, also outside this region
     * @param rivers
     *            places in the rivers around
     */
    public WaterSurvey withMouths(List<Place> sea, List<Place> rivers)
    {
        List<Place> salt = placesOf(true, sea);
        List<Place> fresh = placesOf(false, rivers);
        if (salt.isEmpty() || fresh.isEmpty())
            return this;
        List<Column> mixed = this.columns.stream().map(column ->
        {
            boolean isMouth = switch (column.kind())
            {
                case RIVER -> isNear(column, salt);
                case COAST -> isNear(column, fresh);
                default -> false;
            };
            return isMouth ? column.as(WaterKind.ESTUARY) : column;
        }).toList();
        return new WaterSurvey(mixed, this.landTemperature, this.seaTemperature);
    }

    private List<Place> placesOf(boolean salt, List<Place> around)
    {
        List<Place> places = new ArrayList<>(around);
        for (Column column : this.columns)
            if (salt ? column.kind().isSalt() : column.kind() == WaterKind.RIVER)
                places.add(new Place(column.x(), column.z()));
        return places;
    }

    private static boolean isNear(Column column, List<Place> places)
    {
        return places.stream().anyMatch(place -> Math.hypot(column.x() - place.x, column.z() - place.z) <= MOUTH);
    }

    public record Place(int x, int z)
    {}

    /**
     * @param surface
     *            height of the water's surface
     */
    public record Column(int x, int z, int surface, int depth, WaterKind kind, Set<Ground> ground)
    {
        public Column(int x, int z, int surface, int depth, WaterKind kind)
        {
            this(x, z, surface, depth, kind, Set.of());
        }

        private Column as(WaterKind other)
        {
            return new Column(this.x, this.z, this.surface, this.depth, other, this.ground);
        }
    }

    /** Which part of this kind of water lies over ground that a species likes, from 0 to 1. */
    public double liked(Habitat habitat, WaterKind kind)
    {
        long all = this.columns.stream().filter(column -> column.kind() == kind).count();
        return all == 0 ? 0.0 : (double) this.columns.stream().filter(column -> column.kind() == kind && habitat.likes(column.ground())).count() / all;
    }

    public double temperature(WaterKind kind)
    {
        return kind.isSalt() ? this.seaTemperature : this.landTemperature;
    }

    /** The column this place belongs to, or null if it is no part of the surveyed water. */
    @Nullable
    public Column nearest(int x, int y, int z)
    {
        return this.columns.stream().filter(column -> Math.abs(column.x() - x) <= NEAR && Math.abs(column.z() - z) <= NEAR && y <= column.surface() + 1 && y >= column.surface() - column.depth() - 1)
            .min(Comparator.comparingInt(column -> Math.abs(column.x() - x) + Math.abs(column.z() - z))).orElse(null);
    }

    /** The columns that are deep enough for a species, and wide enough around if it needs that. */
    public List<Column> suitable(Habitat habitat)
    {
        List<Column> deep = this.columns.stream().filter(column -> column.depth() >= habitat.minWaterDepth()).toList();
        int side = (habitat.room() + STEP - 1) / STEP;
        if (side <= 1)
            return deep;
        // A stream that only touches this region counts as narrow. The next one has the rest of it, and looks for itself.
        Map<Place, Column> open = new HashMap<>();
        for (Column column : deep)
            if (column.kind() != WaterKind.CAVE)
                open.put(new Place(column.x(), column.z()), column);
        Set<Column> wide = new LinkedHashSet<>();
        for (Column corner : deep)
        {
            List<Column> square = new ArrayList<>(side * side);
            for (int i = 0; i < side * side; i++)
            {
                Column column = open.get(new Place(corner.x() + i % side * STEP, corner.z() + i / side * STEP));
                if (column == null || column.surface() != corner.surface())
                    break;
                square.add(column);
            }
            if (square.size() == side * side)
                wide.addAll(square);
        }
        return List.copyOf(wide);
    }

    /** Whether one that needs room finds it in this kind of water. Others are not asked: they come from next door if it is too shallow. */
    public boolean hasRoom(Habitat habitat, WaterKind kind)
    {
        return habitat.room() == 0 || suitable(habitat).stream().anyMatch(column -> column.kind() == kind);
    }

    /** Surface in blocks. */
    public double area(WaterKind kind)
    {
        return this.columns.stream().filter(column -> column.kind() == kind).count() * (double) (STEP * STEP);
    }

    /** Water that counts as living space, in blocks. */
    public double volume(WaterKind kind)
    {
        return this.columns.stream().filter(column -> column.kind() == kind).mapToInt(column -> Math.min(column.depth(), COUNTED_DEPTH)).sum() * (double) (STEP * STEP);
    }

    /**
     * Biome borders do not follow the shore: a bay reaches into the plains, a river's edge into the
     * forest. Such water belongs to the river or sea beside it and is not a lake of its own.
     */
    private static List<Column> joinToMainWater(List<Column> columns)
    {
        long still = columns.stream().filter(column -> column.kind() == WaterKind.STILL).count();
        long salt = columns.stream().filter(column -> column.kind().isSalt()).count();
        long river = columns.stream().filter(column -> column.kind() == WaterKind.RIVER).count();
        if (still == 0 || still >= Math.max(salt, river))
            return List.copyOf(columns);
        WaterKind main = salt > river ? WaterKind.COAST : WaterKind.RIVER;
        List<Column> joined = new ArrayList<>(columns.size());
        for (Column column : columns)
            joined.add(column.kind() == WaterKind.STILL ? column.as(main) : column);
        return List.copyOf(joined);
    }
}
