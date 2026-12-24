package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Banded archerfish, Schützenfisch, poisson-archer. Shoots insects off leaves with a jet of water. */
public class BandedArcherfish extends WildFish
{
    public BandedArcherfish(EntityType<? extends BandedArcherfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BANDED_ARCHERFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.banded_archerfish.";
    }
}
