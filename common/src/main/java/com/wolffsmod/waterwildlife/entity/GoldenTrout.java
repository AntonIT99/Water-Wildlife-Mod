package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Golden trout, Goldforelle, truite dorée. From mountain streams above 2100 m. */
public class GoldenTrout extends WildFish
{
    public GoldenTrout(EntityType<? extends GoldenTrout> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GOLDEN_TROUT;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.golden_trout.";
    }
}
