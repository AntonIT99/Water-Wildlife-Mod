package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Medaka or Japanese rice fish, Medaka, médaka. Shoals beneath the surface of rice paddies and ponds. */
public class Medaka extends WildFish
{
    public Medaka(EntityType<? extends Medaka> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MEDAKA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.medaka.";
    }
}
