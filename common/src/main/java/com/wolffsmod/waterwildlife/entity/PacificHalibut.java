package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Pacific halibut, Pazifischer Heilbutt, flétan du Pacifique. A flatfish larger than a man. */
public class PacificHalibut extends WildFish
{
    public PacificHalibut(EntityType<? extends PacificHalibut> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PACIFIC_HALIBUT;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.pacific_halibut.";
    }
}
