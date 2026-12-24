package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Marbled electric ray, Marmor-Zitterrochen, torpille marbrée. A round ray that stuns its prey with a shock. */
public class MarbledElectricRay extends WildFish
{
    public MarbledElectricRay(EntityType<? extends MarbledElectricRay> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MARBLED_ELECTRIC_RAY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.marbled_electric_ray.";
    }
}
