package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Bighead carp, Marmorkarpfen, carpe à grosse tête. Filters the plankton of great lakes. */
public class BigheadCarp extends WildFish
{
    public BigheadCarp(EntityType<? extends BigheadCarp> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BIGHEAD_CARP;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.bighead_carp.";
    }
}
