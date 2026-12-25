package com.wolffsmod.waterwildlife.ecology;

import org.jetbrains.annotations.Nullable;

import java.util.Map;

/**
 * An event as it happens in one region.
 *
 * @param number
 *            tells it from the next of its kind there
 * @param animals
 *            how many of which species it brings
 * @param place
 *            where they meet, or null if they are all over the region
 */
public record Occasion<S extends Inhabitant>(WaterEvent event, long number, Map<S, Integer> animals, @Nullable Place place)
{
    /** In blocks. */
    public record Place(int x, int y, int z)
    {}
}
