package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Grass carp, Graskarpfen, amour blanc. Eats water plants; no other fish is farmed in such numbers. */
public class GrassCarp extends WildFish
{
    public GrassCarp(EntityType<? extends GrassCarp> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GRASS_CARP;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.grass_carp.";
    }
}
