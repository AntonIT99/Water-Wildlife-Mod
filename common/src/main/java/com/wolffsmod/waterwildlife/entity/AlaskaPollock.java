package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Alaska pollock, Alaska-Seelachs, colin d'Alaska. The fish of most fish fingers. */
public class AlaskaPollock extends WildFish
{
    public AlaskaPollock(EntityType<? extends AlaskaPollock> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ALASKA_POLLOCK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.alaska_pollock.";
    }
}
