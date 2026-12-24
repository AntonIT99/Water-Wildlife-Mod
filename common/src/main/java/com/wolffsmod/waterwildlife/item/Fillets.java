package com.wolffsmod.waterwildlife.item;

import com.wolffsmod.waterwildlife.registry.WildSpecies;
import com.wolffsmod.waterwildlife.registry.WildlifeItems;

import net.minecraft.world.item.ItemStack;

/** Cutting up a fish: a large one gives more than a small one, so a plain recipe with a fixed result cannot do it. */
public final class Fillets
{
    private Fillets()
    {}

    /** What the things on a crafting grid give: the fillets of the only fish on it, the arms of the only octopus, or nothing. */
    public static ItemStack cut(Iterable<ItemStack> grid)
    {
        ItemStack fish = ItemStack.EMPTY;
        for (ItemStack stack : grid)
        {
            if (stack.isEmpty())
                continue;
            if (!fish.isEmpty())
                return ItemStack.EMPTY;
            fish = stack;
        }
        WildSpecies species = WildlifeItems.speciesOf(fish);
        // There is not enough meat in a crab to cut it out, none in a jellyfish or starfish, and that of some fish is deadly. Squid and their like are no fish and, but for an octopus, have no arms
        // worth it.
        return species == null || !species.biology().body().hasMeat() || species.biology().poisonous() || species.biology().isSpared()
            ? ItemStack.EMPTY
            : new ItemStack(WildlifeItems.rawMeat(species), species.biology().fillets(FishStacks.length(species, fish)));
    }
}
