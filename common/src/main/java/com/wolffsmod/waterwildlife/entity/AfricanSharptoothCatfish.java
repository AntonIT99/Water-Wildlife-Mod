package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** African sharptooth catfish, Afrikanischer Raubwels, poisson-chat africain. Active at night, and breathes air. */
public class AfricanSharptoothCatfish extends WildFish
{
    public AfricanSharptoothCatfish(EntityType<? extends AfricanSharptoothCatfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.AFRICAN_SHARPTOOTH_CATFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.african_sharptooth_catfish.";
    }
}
