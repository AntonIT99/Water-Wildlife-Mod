package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Muskellunge, Muskellunge, maskinongé. The largest pike. */
public class Muskellunge extends WildFish
{
    public Muskellunge(EntityType<? extends Muskellunge> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MUSKELLUNGE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.muskellunge.";
    }
}
