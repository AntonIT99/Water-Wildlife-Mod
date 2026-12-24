package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Bat ray, Fledermausrochen, raie chauve-souris. Thick-headed ray of bays and kelp that flaps its wings. */
public class BatRay extends WildFish
{
    public BatRay(EntityType<? extends BatRay> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BAT_RAY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.bat_ray.";
    }
}
