package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Redtail catfish, Rotflossen-Antennenwels, poisson-chat à queue rouge. Lies about on the bottom until something edible comes by. */
public class RedtailCatfish extends WildFish
{
    public RedtailCatfish(EntityType<? extends RedtailCatfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.REDTAIL_CATFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.redtail_catfish.";
    }
}
