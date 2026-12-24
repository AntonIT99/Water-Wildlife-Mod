package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Pilot fish, Lotsenfisch, poisson-pilote. Travels with sharks, rays and turtles. */
public class PilotFish extends WildFish
{
    public PilotFish(EntityType<? extends PilotFish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PILOT_FISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.pilot_fish.";
    }
}
