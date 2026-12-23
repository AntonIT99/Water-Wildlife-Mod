package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Pacific herring, Pazifischer Hering, hareng du Pacifique. Feeds half the North Pacific. */
public class PacificHerring extends WildFish
{
    public PacificHerring(EntityType<? extends PacificHerring> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PACIFIC_HERRING;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.pacific_herring.";
    }
}
