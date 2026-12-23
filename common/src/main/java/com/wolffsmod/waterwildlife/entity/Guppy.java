package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Guppy, Guppy, guppy. Small males in colours that no two of them share, and larger plain females. */
public class Guppy extends WildFish
{
    public Guppy(EntityType<? extends Guppy> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GUPPY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.guppy.";
    }
}
