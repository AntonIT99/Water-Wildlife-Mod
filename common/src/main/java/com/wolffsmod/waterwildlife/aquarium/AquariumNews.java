package com.wolffsmod.waterwildlife.aquarium;

import net.minecraft.network.chat.Component;

import java.util.List;

/**
 * What the window of an aquarium says, as the server knows it.
 *
 * @param water
 *            how much there is of it, and how much is in use
 */
public record AquariumNews(Component water, List<Resident> residents)
{
    /**
     * All animals of one kind.
     *
     * @param item
     *            the id of the item that stands for it
     * @param lines
     *            its name and how it fares
     */
    public record Resident(String item, int count, List<Component> lines)
    {}
}
