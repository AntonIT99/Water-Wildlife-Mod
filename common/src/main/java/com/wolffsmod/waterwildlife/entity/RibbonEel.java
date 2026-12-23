package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Ribbon eel, Nasenmuräne, murène ruban. Peers out of its hole in the sand. */
public class RibbonEel extends WildFish
{
    public RibbonEel(EntityType<? extends RibbonEel> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.RIBBON_EEL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.ribbon_eel.";
    }
}
