package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Crucian carp, Karausche, carassin commun. The golden fish of weedy ponds, which outlives winters without oxygen. */
public class CrucianCarp extends WildFish
{
    public CrucianCarp(EntityType<? extends CrucianCarp> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CRUCIAN_CARP;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.crucian_carp.";
    }
}
