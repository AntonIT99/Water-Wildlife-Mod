package com.wolffsmod.waterwildlife.biology;

/**
 * How a whale breathes out at the surface, by which whalers knew the species from afar.
 *
 * @param ahead
 *            where the blowhole is, from the middle of the animal and as a share of its length
 * @param up
 *            how high it lies above the belly, as a share of the length
 * @param height
 *            how high the cloud rises, in m
 * @param slanted
 *            whether it goes forwards and to the left instead of straight up
 */
public record Blow(double ahead, double up, double height, boolean slanted)
{}
