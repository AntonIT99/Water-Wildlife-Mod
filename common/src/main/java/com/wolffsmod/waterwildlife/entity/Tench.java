package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Tench, Schleie, tanche. Roots in the mud of weedy waters after dark. */
public class Tench extends WildFish
{
    public Tench(EntityType<? extends Tench> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.TENCH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.tench.";
    }
}
