package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Goonch or giant devil catfish, Teufelswels, silure diable. Clings to the bed of Himalayan rapids. */
public class Goonch extends WildFish
{
    public Goonch(EntityType<? extends Goonch> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GOONCH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.goonch.";
    }
}
