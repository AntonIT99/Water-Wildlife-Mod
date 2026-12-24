package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Spined loach, Steinbeißer, loche de rivière. Lies buried in sand by day and chews through it by night. */
public class SpinedLoach extends WildFish
{
    public SpinedLoach(EntityType<? extends SpinedLoach> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SPINED_LOACH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.spined_loach.";
    }
}
