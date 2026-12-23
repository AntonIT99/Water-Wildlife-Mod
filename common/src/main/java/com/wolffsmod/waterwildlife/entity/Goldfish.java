package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Goldfish, Goldfisch, poisson rouge. The wild one is bronze. */
public class Goldfish extends WildFish
{
    public Goldfish(EntityType<? extends Goldfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GOLDFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.goldfish.";
    }
}
