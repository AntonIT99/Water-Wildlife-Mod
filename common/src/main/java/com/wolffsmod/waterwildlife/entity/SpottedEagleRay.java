package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Spotted eagle ray, Gefleckter Adlerrochen, aigle de mer léopard. White spots, a duck bill and a very long tail. */
public class SpottedEagleRay extends WildFish
{
    public SpottedEagleRay(EntityType<? extends SpottedEagleRay> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SPOTTED_EAGLE_RAY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.spotted_eagle_ray.";
    }
}
