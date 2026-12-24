package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Leatherback turtle, Lederschildkröte, tortue luth. Follows the jellyfish across whole oceans. */
public class LeatherbackTurtle extends WildFish
{
    public LeatherbackTurtle(EntityType<? extends LeatherbackTurtle> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LEATHERBACK_TURTLE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.leatherback_turtle.";
    }
}
