package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Common eagle ray, Gewöhnlicher Adlerrochen, aigle de mer commun. A plain brown ray with pointed wings and a whip of a tail. */
public class CommonEagleRay extends WildFish
{
    public CommonEagleRay(EntityType<? extends CommonEagleRay> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COMMON_EAGLE_RAY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.common_eagle_ray.";
    }
}
