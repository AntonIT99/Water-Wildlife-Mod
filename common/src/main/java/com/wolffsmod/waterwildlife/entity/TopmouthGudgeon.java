package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Topmouth gudgeon, Blaubandbärbling, goujon asiatique. Small shoals of weedy ponds; the larger males guard the eggs. */
public class TopmouthGudgeon extends WildFish
{
    public TopmouthGudgeon(EntityType<? extends TopmouthGudgeon> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.TOPMOUTH_GUDGEON;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.topmouth_gudgeon.";
    }
}
