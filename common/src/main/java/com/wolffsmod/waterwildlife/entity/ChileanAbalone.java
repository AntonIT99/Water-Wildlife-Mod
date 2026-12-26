package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Chilean Abalone, Chilenische Abalone, Concholepas. */
public class ChileanAbalone extends WildWalker
{
    public ChileanAbalone(EntityType<? extends ChileanAbalone> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CHILEAN_ABALONE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.chilean_abalone.";
    }
}
