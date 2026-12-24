package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Silver perch, Silberbarsch, perche argentée. Shoals near the surface of the Murray and Darling. */
public class SilverPerch extends WildFish
{
    public SilverPerch(EntityType<? extends SilverPerch> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SILVER_PERCH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.silver_perch.";
    }
}
