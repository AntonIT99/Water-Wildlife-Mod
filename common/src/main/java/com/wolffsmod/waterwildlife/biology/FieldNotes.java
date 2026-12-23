package com.wolffsmod.waterwildlife.biology;

import java.util.List;

/**
 * Published facts that only the field guide tells. Where our animals settle is their habitat, and what they
 * hunt is their {@link Hunting}: both have to make do with Minecraft's waters and with the species of this mod.
 *
 * @param shallowest
 *            the least depth it is known from, in m
 * @param deepest
 *            the greatest one, or {@link #UNKNOWN_DEPTH}
 * @param food
 *            what it mainly eats, the most important first. Empty if nobody has published it
 */
public record FieldNotes(int shallowest, int deepest, List<Food> food)
{
    public static final int UNKNOWN_DEPTH = 0;

    public FieldNotes(int shallowest, int deepest, Food... food)
    {
        this(shallowest, deepest, List.of(food));
    }

    public boolean isDepthKnown()
    {
        return this.deepest != UNKNOWN_DEPTH;
    }
}
