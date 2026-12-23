package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Red-bellied piranha, Roter Piranha, piranha à ventre rouge. Keeps to a shoal for safety and hunts for itself. */
public class RedBelliedPiranha extends WildFish
{
    public RedBelliedPiranha(EntityType<? extends RedBelliedPiranha> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.RED_BELLIED_PIRANHA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.red_bellied_piranha.";
    }
}
