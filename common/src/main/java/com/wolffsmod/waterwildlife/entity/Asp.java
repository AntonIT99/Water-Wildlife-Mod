package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Asp, Rapfen, aspe. A carp that hunts fish near the surface of large rivers. */
public class Asp extends WildFish
{
    public Asp(EntityType<? extends Asp> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ASP;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.asp.";
    }
}
