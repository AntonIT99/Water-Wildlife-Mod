package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Thornback ray, Nagelrochen, raie bouclée. Kite-shaped, brown, with thorns on back and tail. */
public class ThornbackRay extends WildFish
{
    public ThornbackRay(EntityType<? extends ThornbackRay> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.THORNBACK_RAY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.thornback_ray.";
    }
}
