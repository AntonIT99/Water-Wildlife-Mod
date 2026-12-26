package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Central American River Turtle, Tabascoschildkröte, Tortue de Tabasco. */
public class CentralAmericanRiverTurtle extends WildFish
{
    public CentralAmericanRiverTurtle(EntityType<? extends CentralAmericanRiverTurtle> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CENTRAL_AMERICAN_RIVER_TURTLE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.central_american_river_turtle.";
    }
}
