package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Rummy-nose tetra, Rotkopfsalmler, tétra à nez rouge. Keeps the tightest shoals of all tetras. */
public class RummyNoseTetra extends WildFish
{
    public RummyNoseTetra(EntityType<? extends RummyNoseTetra> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.RUMMY_NOSE_TETRA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.rummy_nose_tetra.";
    }
}
