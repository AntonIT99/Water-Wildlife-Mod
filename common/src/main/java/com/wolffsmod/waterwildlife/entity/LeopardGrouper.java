package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Leopard grouper, Leopard-Zackenbarsch, mérou léopard. Hunts shoals at dusk; one in a hundred is golden. */
public class LeopardGrouper extends WildFish
{
    public LeopardGrouper(EntityType<? extends LeopardGrouper> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LEOPARD_GROUPER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.leopard_grouper.";
    }
}
