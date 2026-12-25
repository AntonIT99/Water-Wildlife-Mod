package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** European smelt, Stint, éperlan. Smells of cucumber. */
public class EuropeanSmelt extends WildFish
{
    public EuropeanSmelt(EntityType<? extends EuropeanSmelt> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EUROPEAN_SMELT;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.european_smelt.";
    }
}
