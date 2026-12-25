package com.wolffsmod.waterwildlife.ecology;

import org.jetbrains.annotations.Nullable;

/**
 * What the country looks like, as far as regions of the world follow it: a border between two of them is believable where taiga turns into
 * plains, and is not in the middle of a forest.
 */
@FunctionalInterface
public interface Landscape
{
    /** For regions that do not follow it. */
    Landscape UNKNOWN = (cellX, cellZ) -> null;

    /** The zone of a cell of {@link Community#CELL_SIZE}, always the same for the same cell. Null if it cannot be told. */
    @Nullable
    Zone at(int cellX, int cellZ);

    /** Few on purpose: with more of them regions would become a patchwork. */
    enum Zone
    {
        COLD, TEMPERATE, WARM;

        /** Taiga has 0.25, meadows 0.5, plains 0.8 and jungle 0.95. */
        public static Zone ofLand(double temperature)
        {
            if (temperature < 0.4)
                return COLD;
            return temperature < 0.92 ? TEMPERATE : WARM;
        }

        /** Cold seas have 0.25, temperate ones 0.5 and lukewarm ones 0.75. */
        public static Zone ofSea(double temperature)
        {
            if (temperature < 0.4)
                return COLD;
            return temperature < 0.65 ? TEMPERATE : WARM;
        }
    }
}
