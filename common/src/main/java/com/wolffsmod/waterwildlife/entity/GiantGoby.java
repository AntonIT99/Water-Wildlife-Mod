package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Giant goby, Riesengrundel, gobie céphalote. The largest goby of its shores, at home in rock pools. */
public class GiantGoby extends WildFish
{
    public GiantGoby(EntityType<? extends GiantGoby> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GIANT_GOBY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.giant_goby.";
    }
}
