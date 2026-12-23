package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Pumpkinseed, Sonnenbarsch, perche soleil. A colourful sunfish of weedy shores that crushes snails. */
public class Pumpkinseed extends WildFish
{
    public Pumpkinseed(EntityType<? extends Pumpkinseed> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PUMPKINSEED;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.pumpkinseed.";
    }
}
