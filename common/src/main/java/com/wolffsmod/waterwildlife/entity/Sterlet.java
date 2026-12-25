package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Sterlet, Sterlet, sterlet. The smallest sturgeon of Europe, with a long, upturned snout. */
public class Sterlet extends WildFish
{
    public Sterlet(EntityType<? extends Sterlet> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.STERLET;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.sterlet.";
    }
}
