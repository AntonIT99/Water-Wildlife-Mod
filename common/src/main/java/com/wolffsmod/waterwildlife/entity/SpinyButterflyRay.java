package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Spiny butterfly ray, Schmetterlingsrochen, raie-papillon épineuse. Far wider than long, with a stub of a tail. */
public class SpinyButterflyRay extends WildFish
{
    public SpinyButterflyRay(EntityType<? extends SpinyButterflyRay> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SPINY_BUTTERFLY_RAY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.spiny_butterfly_ray.";
    }
}
