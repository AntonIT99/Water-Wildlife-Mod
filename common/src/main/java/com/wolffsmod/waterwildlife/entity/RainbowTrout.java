package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Rainbow trout, Regenbogenforelle, truite arc-en-ciel. Holds its place in cold currents and takes what drifts by. */
public class RainbowTrout extends WildFish
{
    public RainbowTrout(EntityType<? extends RainbowTrout> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.RAINBOW_TROUT;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.rainbow_trout.";
    }
}
