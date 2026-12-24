package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Tubular sea cucumber, Röhrenholothurie, holothurie tubuleuse. Eats sand and cleans it. */
public class TubularSeaCucumber extends WildWalker
{
    public TubularSeaCucumber(EntityType<? extends TubularSeaCucumber> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.TUBULAR_SEA_CUCUMBER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.tubular_sea_cucumber.";
    }
}
