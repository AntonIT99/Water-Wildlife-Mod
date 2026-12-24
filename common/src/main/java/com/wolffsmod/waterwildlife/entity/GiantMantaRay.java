package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Giant manta ray, Riesenmanta, raie manta géante. The largest ray, filters plankton with two head fins. */
public class GiantMantaRay extends WildFish
{
    public GiantMantaRay(EntityType<? extends GiantMantaRay> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GIANT_MANTA_RAY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.giant_manta_ray.";
    }
}
