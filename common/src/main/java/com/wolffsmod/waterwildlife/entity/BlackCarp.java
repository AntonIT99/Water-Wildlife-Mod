package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Black carp, Schwarzer Amur, carpe noire. Crushes snails with teeth in its throat. */
public class BlackCarp extends WildFish
{
    public BlackCarp(EntityType<? extends BlackCarp> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLACK_CARP;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.black_carp.";
    }
}
