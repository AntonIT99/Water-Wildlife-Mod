package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Bogue, Gelbstriemen, bogue. Silver shoals that rise to the surface at night. */
public class Bogue extends WildFish
{
    public Bogue(EntityType<? extends Bogue> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BOGUE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.bogue.";
    }
}
