package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Sooty grunter, Schwarzer Grunzbarsch, grogneur noir. Dark stout fish of the rivers of northern Australia. */
public class SootyGrunter extends WildFish
{
    public SootyGrunter(EntityType<? extends SootyGrunter> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SOOTY_GRUNTER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.sooty_grunter.";
    }
}
