package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Bay anchovy, Buchtensardelle, anchois américain. The most common fish of many American bays. */
public class BayAnchovy extends WildFish
{
    public BayAnchovy(EntityType<? extends BayAnchovy> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BAY_ANCHOVY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.bay_anchovy.";
    }
}
