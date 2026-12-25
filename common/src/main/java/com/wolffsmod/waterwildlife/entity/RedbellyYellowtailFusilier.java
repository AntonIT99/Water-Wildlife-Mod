package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Redbelly yellowtail fusilier, Rotbauch-Füsilier, fusilier à ventre rouge. Streams along the reef edge in schools. */
public class RedbellyYellowtailFusilier extends WildFish
{
    public RedbellyYellowtailFusilier(EntityType<? extends RedbellyYellowtailFusilier> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.REDBELLY_YELLOWTAIL_FUSILIER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.redbelly_yellowtail_fusilier.";
    }
}
