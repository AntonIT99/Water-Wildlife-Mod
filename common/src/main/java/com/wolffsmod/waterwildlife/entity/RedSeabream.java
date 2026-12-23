package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Red seabream, Japanische Goldbrasse, pagre du Japon. Japan's fish for every feast. */
public class RedSeabream extends WildFish
{
    public RedSeabream(EntityType<? extends RedSeabream> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.RED_SEABREAM;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.red_seabream.";
    }
}
