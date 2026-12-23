package com.wolffsmod.waterwildlife.biology;

/**
 * What hangs down from the bell of a jellyfish.
 *
 * @param reach
 *            how far arms and tentacles usually trail below the bell, as a share of its width: that long they are drawn, and
 *            that far they sting
 * @param sting
 *            what their touch does to a person
 */
public record Tentacles(double reach, Sting sting)
{}
