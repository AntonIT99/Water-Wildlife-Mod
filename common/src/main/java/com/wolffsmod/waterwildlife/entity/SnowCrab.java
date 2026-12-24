package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Snow crab, Schneekrabbe, crabe des neiges. Stalks over the mud of icy seas. */
public class SnowCrab extends WildWalker
{
    public SnowCrab(EntityType<? extends SnowCrab> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SNOW_CRAB;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.snow_crab.";
    }
}
