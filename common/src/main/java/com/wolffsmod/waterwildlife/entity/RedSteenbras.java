package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Red Steenbras, Roter Steenbras, Denté du Cap. */
public class RedSteenbras extends WildFish
{
    public RedSteenbras(EntityType<? extends RedSteenbras> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.RED_STEENBRAS;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.red_steenbras.";
    }
}
