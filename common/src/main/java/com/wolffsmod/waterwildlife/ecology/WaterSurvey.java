package com.wolffsmod.waterwildlife.ecology;

import org.jetbrains.annotations.Nullable;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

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

    public WaterSurvey
    {
        columns = joinToMainWater(columns);
    }

    /**
     * @param surface
     *            height of the water's surface
     */
    public record Column(int x, int z, int surface, int depth, WaterKind kind)
    {}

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
            joined.add(column.kind() == WaterKind.STILL ? new Column(column.x(), column.z(), column.surface(), column.depth(), main) : column);
        return List.copyOf(joined);
    }
}
