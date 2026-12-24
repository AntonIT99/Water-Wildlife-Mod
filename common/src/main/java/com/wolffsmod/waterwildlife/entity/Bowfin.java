package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Bowfin, Kahlhecht, amie. Last of a family from the age of dinosaurs; it breathes air. */
public class Bowfin extends WildFish
{
    public Bowfin(EntityType<? extends Bowfin> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BOWFIN;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.bowfin.";
    }
}
