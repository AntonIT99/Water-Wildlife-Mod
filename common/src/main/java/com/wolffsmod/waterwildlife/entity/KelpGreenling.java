package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Kelp greenling, Kelpgrünling, sourcil de varech. Male and female look like two species. */
public class KelpGreenling extends WildFish
{
    public KelpGreenling(EntityType<? extends KelpGreenling> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.KELP_GREENLING;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.kelp_greenling.";
    }
}
