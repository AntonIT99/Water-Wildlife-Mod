package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Climbing perch, Kletterfisch, perche grimpeuse. Breathes air and thrives in stagnant ditches. */
public class ClimbingPerch extends WildFish
{
    public ClimbingPerch(EntityType<? extends ClimbingPerch> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CLIMBING_PERCH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.climbing_perch.";
    }
}
