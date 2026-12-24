package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Reef stonefish, Echter Steinfisch, poisson-pierre. Looks like an overgrown stone and stings badly. */
public class ReefStonefish extends WildFish
{
    public ReefStonefish(EntityType<? extends ReefStonefish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.REEF_STONEFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.reef_stonefish.";
    }
}
