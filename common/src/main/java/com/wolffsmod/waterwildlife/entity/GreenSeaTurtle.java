package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Green sea turtle, Suppenschildkröte, tortue verte. Large smooth turtle that grazes sea grass. */
public class GreenSeaTurtle extends WildFish
{
    public GreenSeaTurtle(EntityType<? extends GreenSeaTurtle> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GREEN_SEA_TURTLE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.green_sea_turtle.";
    }
}
