package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Arrau turtle, Arrauschildkröte, tortue arrau. The largest river turtle of South America, once in thousands on its beaches. */
public class ArrauTurtle extends WildFish
{
    public ArrauTurtle(EntityType<? extends ArrauTurtle> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ARRAU_TURTLE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.arrau_turtle.";
    }
}
