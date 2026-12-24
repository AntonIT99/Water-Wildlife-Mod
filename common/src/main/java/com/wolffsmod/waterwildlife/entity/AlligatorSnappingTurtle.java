package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Alligator snapping turtle, Geierschildkröte, tortue alligator. Lies on the bottom with its mouth open and lures fish with a worm on its tongue. */
public class AlligatorSnappingTurtle extends WildFish
{
    public AlligatorSnappingTurtle(EntityType<? extends AlligatorSnappingTurtle> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ALLIGATOR_SNAPPING_TURTLE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.alligator_snapping_turtle.";
    }
}
