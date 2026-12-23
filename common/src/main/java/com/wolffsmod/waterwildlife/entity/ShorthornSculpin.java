package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Shorthorn sculpin, Seeskorpion, chaboisseau à épines courtes. All head and fins, and hard to see on the bottom. */
public class ShorthornSculpin extends WildFish
{
    public ShorthornSculpin(EntityType<? extends ShorthornSculpin> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SHORTHORN_SCULPIN;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.shorthorn_sculpin.";
    }
}
