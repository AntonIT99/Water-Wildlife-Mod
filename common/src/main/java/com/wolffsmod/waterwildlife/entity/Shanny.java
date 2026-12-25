package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Shanny, Schan, blennie mordocet. The blenny of Atlantic rock pools, without tentacles on its head. */
public class Shanny extends WildFish
{
    public Shanny(EntityType<? extends Shanny> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SHANNY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.shanny.";
    }
}
