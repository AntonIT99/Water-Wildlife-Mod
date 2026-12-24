package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Mangar or pike barbel, Hechtbarbe, mangar. The giant among the barbels hunts fish in the Euphrates and Tigris. */
public class Mangar extends WildFish
{
    public Mangar(EntityType<? extends Mangar> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MANGAR;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.mangar.";
    }
}
