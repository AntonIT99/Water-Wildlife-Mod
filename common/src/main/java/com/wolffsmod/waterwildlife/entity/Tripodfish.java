package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Tripodfish, Dreibeinfisch, poisson trépied. Stands on three fin rays and waits for its food to drift by. */
public class Tripodfish extends WildFish
{
    public Tripodfish(EntityType<? extends Tripodfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.TRIPODFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.tripodfish.";
    }
}
