package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** European pond turtle, Europäische Sumpfschildkröte, cistude d'Europe. Basks on the bank and slips into the water when someone comes. */
public class EuropeanPondTurtle extends WildFish
{
    public EuropeanPondTurtle(EntityType<? extends EuropeanPondTurtle> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EUROPEAN_POND_TURTLE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.european_pond_turtle.";
    }
}
