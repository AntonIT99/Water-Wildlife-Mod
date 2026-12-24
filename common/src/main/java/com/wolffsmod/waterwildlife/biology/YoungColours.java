package com.wolffsmod.waterwildlife.biology;

/**
 * Colours that a species has only while it is small. Each one changes when it reaches the length, also in a tank.
 *
 * @param until
 *            length from which it looks like a grown-up one, in cm
 * @param shortest
 *            length of the smallest young one in the wild, in cm
 * @param oneIn
 *            one in how many wild ones is so young. An estimate for all: most young hide in the reef
 */
public record YoungColours(double until, double shortest, int oneIn)
{}
