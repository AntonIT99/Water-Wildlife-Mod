package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Amur carp, Amurkarpfen, carpe de l'Amour. The wild carp of East Asia, from which koi were bred. */
public class AmurCarp extends WildFish
{
    public AmurCarp(EntityType<? extends AmurCarp> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.AMUR_CARP;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.amur_carp.";
    }
}
