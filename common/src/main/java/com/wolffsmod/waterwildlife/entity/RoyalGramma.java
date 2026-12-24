package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Royal gramma, Königs-Feenbarsch, gramma royal. Violet in front, yellow behind. */
public class RoyalGramma extends WildFish
{
    public RoyalGramma(EntityType<? extends RoyalGramma> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ROYAL_GRAMMA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.royal_gramma.";
    }
}
