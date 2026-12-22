package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/**
 * European perch, Flussbarsch, perche commune. Lives in shoals by day and rests on the bottom at
 * night; the large old ones keep to themselves.
 */
public class EuropeanPerch extends WildFish
{
    public EuropeanPerch(EntityType<? extends EuropeanPerch> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EUROPEAN_PERCH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.european_perch.";
    }
}
