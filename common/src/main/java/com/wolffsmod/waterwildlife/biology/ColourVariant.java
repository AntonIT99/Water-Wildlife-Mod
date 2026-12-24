package com.wolffsmod.waterwildlife.biology;

/**
 * Another colour of the same species that turns up now and then, whatever the sex and length.
 *
 * @param name
 *            what its files and saved animals call it: its texture is that of the species with "_" and this added, and "male" and "young" are taken
 * @param oneIn
 *            one in how many wild ones has it
 */
public record ColourVariant(String name, int oneIn)
{}
