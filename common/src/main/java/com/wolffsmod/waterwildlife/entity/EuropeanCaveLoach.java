package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** European cave loach, Höhlenschmerle, loche cavernicole. The first cave fish found in Europe, in 2015. */
public class EuropeanCaveLoach extends WildFish
{
    public EuropeanCaveLoach(EntityType<? extends EuropeanCaveLoach> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EUROPEAN_CAVE_LOACH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.european_cave_loach.";
    }
}
