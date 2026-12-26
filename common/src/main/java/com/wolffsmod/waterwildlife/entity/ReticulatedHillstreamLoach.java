package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Reticulated Hillstream Loach, Tiger-Flossensauger, Loche de torrent tigrée. */
public class ReticulatedHillstreamLoach extends WildFish
{
    public ReticulatedHillstreamLoach(EntityType<? extends ReticulatedHillstreamLoach> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.RETICULATED_HILLSTREAM_LOACH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.reticulated_hillstream_loach.";
    }
}
