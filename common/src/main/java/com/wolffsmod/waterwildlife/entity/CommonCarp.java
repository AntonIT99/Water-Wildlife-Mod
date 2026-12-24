package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Common carp, Karpfen, carpe commune. Grubs in the mud of warm, slow waters. */
public class CommonCarp extends WildFish
{
    public CommonCarp(EntityType<? extends CommonCarp> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COMMON_CARP;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.common_carp.";
    }
}
