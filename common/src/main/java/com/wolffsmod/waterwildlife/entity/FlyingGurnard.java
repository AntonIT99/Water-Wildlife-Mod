package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Flying gurnard, Flughahn, grondin volant. Walks over the sand and spreads huge fins with blue spots. */
public class FlyingGurnard extends WildFish
{
    public FlyingGurnard(EntityType<? extends FlyingGurnard> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.FLYING_GURNARD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.flying_gurnard.";
    }
}
