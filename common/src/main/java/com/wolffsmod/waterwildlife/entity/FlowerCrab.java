package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Flower crab, Blaue Schwimmkrabbe, étrille pélagique. Buries itself in the sand by day. */
public class FlowerCrab extends WildFish
{
    public FlowerCrab(EntityType<? extends FlowerCrab> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.FLOWER_CRAB;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.flower_crab.";
    }
}
