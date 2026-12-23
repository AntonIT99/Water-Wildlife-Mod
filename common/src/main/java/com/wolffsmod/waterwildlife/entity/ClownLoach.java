package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Clown loach, Prachtschmerle, loche clown. Orange with three black bands, in groups on the river bed. */
public class ClownLoach extends WildFish
{
    public ClownLoach(EntityType<? extends ClownLoach> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CLOWN_LOACH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.clown_loach.";
    }
}
