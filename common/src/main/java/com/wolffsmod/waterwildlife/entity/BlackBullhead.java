package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Black bullhead, Schwarzer Zwergwels, poisson-chat. From North America, and long since in half of Europe. */
public class BlackBullhead extends WildFish
{
    public BlackBullhead(EntityType<? extends BlackBullhead> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLACK_BULLHEAD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.black_bullhead.";
    }
}
