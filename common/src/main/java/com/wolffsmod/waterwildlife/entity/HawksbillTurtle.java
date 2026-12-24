package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Hawksbill turtle, Echte Karettschildkröte, tortue imbriquée. Beaked turtle with overlapping plates. */
public class HawksbillTurtle extends WildFish
{
    public HawksbillTurtle(EntityType<? extends HawksbillTurtle> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.HAWKSBILL_TURTLE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.hawksbill_turtle.";
    }
}
