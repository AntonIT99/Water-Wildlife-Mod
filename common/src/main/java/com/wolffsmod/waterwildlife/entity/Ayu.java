package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Ayu or sweetfish, Ayu, ayu. Scrapes algae off the stones of fast rivers. */
public class Ayu extends WildFish
{
    public Ayu(EntityType<? extends Ayu> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.AYU;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.ayu.";
    }
}
