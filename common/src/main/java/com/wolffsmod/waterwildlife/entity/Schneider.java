package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Schneider, spirlin. A small shoaling fish of clear streams with a seam along its side. */
public class Schneider extends WildFish
{
    public Schneider(EntityType<? extends Schneider> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SCHNEIDER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.schneider.";
    }
}
