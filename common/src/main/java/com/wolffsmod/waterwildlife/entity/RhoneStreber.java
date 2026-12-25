package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Rhône streber, Rhône-Streber, apron du Rhône. A small perch without a swim bladder, found in one river basin only. */
public class RhoneStreber extends WildFish
{
    public RhoneStreber(EntityType<? extends RhoneStreber> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.RHONE_STREBER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.rhone_streber.";
    }
}
