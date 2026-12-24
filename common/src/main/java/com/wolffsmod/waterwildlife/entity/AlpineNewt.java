package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Alpine newt, Bergmolch, triton alpestre. Orange below; walks over the beds of ponds, swims with its tail, and goes ashore on rainy nights. */
public class AlpineNewt extends WildFish
{
    public AlpineNewt(EntityType<? extends AlpineNewt> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ALPINE_NEWT;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.alpine_newt.";
    }
}
