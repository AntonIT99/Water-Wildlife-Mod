package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** European anchovy, Sardelle, anchois. Great silver shoals of the open sea, food for nearly every hunter there. */
public class EuropeanAnchovy extends WildFish
{
    public EuropeanAnchovy(EntityType<? extends EuropeanAnchovy> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EUROPEAN_ANCHOVY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.european_anchovy.";
    }
}
