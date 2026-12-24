package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Yellowcheek, Gelbwange, joue jaune. A fast fish hunter of up to two metres. */
public class Yellowcheek extends WildFish
{
    public Yellowcheek(EntityType<? extends Yellowcheek> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.YELLOWCHEEK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.yellowcheek.";
    }
}
