package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Silver carp, Silberkarpfen, carpe argentée. Filters algae from the water. */
public class SilverCarp extends WildFish
{
    public SilverCarp(EntityType<? extends SilverCarp> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SILVER_CARP;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.silver_carp.";
    }
}
