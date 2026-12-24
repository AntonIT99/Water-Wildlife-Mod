package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Pig-nosed turtle, Papua-Weichschildkröte, tortue à nez de cochon. A river turtle with the flippers of a sea turtle and a snout of its own. */
public class PigNosedTurtle extends WildFish
{
    public PigNosedTurtle(EntityType<? extends PigNosedTurtle> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PIG_NOSED_TURTLE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.pig_nosed_turtle.";
    }
}
