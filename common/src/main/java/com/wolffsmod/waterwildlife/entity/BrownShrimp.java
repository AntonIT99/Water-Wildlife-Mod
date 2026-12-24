package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Brown shrimp, Nordseegarnele, crevette grise. Changes its colour with the sand it hides in. */
public class BrownShrimp extends WildFish
{
    public BrownShrimp(EntityType<? extends BrownShrimp> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BROWN_SHRIMP;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.brown_shrimp.";
    }
}
