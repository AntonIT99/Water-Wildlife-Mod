package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Loggerhead turtle, Unechte Karettschildkröte, tortue caouanne. Rows itself along with its front flippers and comes up for air. */
public class LoggerheadTurtle extends WildFish
{
    public LoggerheadTurtle(EntityType<? extends LoggerheadTurtle> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LOGGERHEAD_TURTLE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.loggerhead_turtle.";
    }
}
