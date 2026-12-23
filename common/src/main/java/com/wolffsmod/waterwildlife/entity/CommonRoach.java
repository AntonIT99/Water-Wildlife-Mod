package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Common roach, Rotauge, gardon. Shoals in every lake and river, and what most hunters there live on. */
public class CommonRoach extends WildFish
{
    public CommonRoach(EntityType<? extends CommonRoach> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COMMON_ROACH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.common_roach.";
    }
}
