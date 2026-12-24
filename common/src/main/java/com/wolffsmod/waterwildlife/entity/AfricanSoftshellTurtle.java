package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** African softshell turtle, Afrikanische Weichschildkröte, trionyx du Nil. As large as a cartwheel, at home in the Nile and on Mediterranean coasts. */
public class AfricanSoftshellTurtle extends WildFish
{
    public AfricanSoftshellTurtle(EntityType<? extends AfricanSoftshellTurtle> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.AFRICAN_SOFTSHELL_TURTLE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.african_softshell_turtle.";
    }
}
