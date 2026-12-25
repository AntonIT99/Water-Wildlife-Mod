package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Undulate ray, Perlrochen, raie brunette. Dark waves edged with white pearls run over its back. */
public class UndulateRay extends WildFish
{
    public UndulateRay(EntityType<? extends UndulateRay> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.UNDULATE_RAY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.undulate_ray.";
    }
}
