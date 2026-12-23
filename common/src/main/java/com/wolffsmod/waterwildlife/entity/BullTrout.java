package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Bull trout, Stierforelle, omble à tête plate. A char that hunts in the cold rivers of the Rocky Mountains. */
public class BullTrout extends WildFish
{
    public BullTrout(EntityType<? extends BullTrout> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BULL_TROUT;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.bull_trout.";
    }
}
